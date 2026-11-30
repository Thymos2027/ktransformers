// SPDX-License-Identifier: Apache-2.0
// Persistent NUMA-pinned C++ copy pool with ARM64 non-temporal stores (STNP)
// for zero-GIL, low-contention GGUF memmap -> pinned host ping-pong staging.
//
// Extended for TP2 slicing:
//   - kt_copy_pool_copy_layer:    original contiguous copy (TP=1 / EP2).
//   - kt_copy_pool_copy_layer_tp: TP-sharded copy where gate/up slice rows per expert
//                                 and down slices each row's packed MXFP4 blocks (e.g. 544B of 1088B)
//                                 with full 16B-aligned STNP and a single barrier per worker thread.
#include <cstdint>
#include <cstring>
#include <pthread.h>
#include <sched.h>
#include <vector>

namespace {

static inline void copy_bytes_nobarrier(uint8_t *dst, const uint8_t *src, size_t n, int use_nt) {
#if defined(__aarch64__)
    if (use_nt && n >= 16) {
        size_t i = 0;
        size_t mis = reinterpret_cast<uintptr_t>(dst) & 15ULL;
        if (mis) {
            size_t head = 16 - mis;
            if (head > n) head = n;
            std::memcpy(dst, src, head);
            i += head;
        }
        for (; i + 64 <= n; i += 64) {
            uint64_t a0, a1, a2, a3, a4, a5, a6, a7;
            const uint8_t *s = src + i;
            uint8_t *d = dst + i;
            __asm__ volatile(
                "ldp %0, %1, [%8, #0]\n"
                "ldp %2, %3, [%8, #16]\n"
                "ldp %4, %5, [%8, #32]\n"
                "ldp %6, %7, [%8, #48]\n"
                "stnp %0, %1, [%9, #0]\n"
                "stnp %2, %3, [%9, #16]\n"
                "stnp %4, %5, [%9, #32]\n"
                "stnp %6, %7, [%9, #48]\n"
                : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3),
                  "=&r"(a4), "=&r"(a5), "=&r"(a6), "=&r"(a7)
                : "r"(s), "r"(d)
                : "memory"
            );
        }
        for (; i + 16 <= n; i += 16) {
            uint64_t a0, a1;
            const uint8_t *s = src + i;
            uint8_t *d = dst + i;
            __asm__ volatile(
                "ldp %0, %1, [%2, #0]\n"
                "stnp %0, %1, [%3, #0]\n"
                : "=&r"(a0), "=&r"(a1)
                : "r"(s), "r"(d)
                : "memory"
            );
        }
        if (i < n) {
            std::memcpy(dst + i, src + i, n - i);
        }
        return;
    }
#else
    (void)use_nt;
#endif
    std::memcpy(dst, src, n);
}

static inline void nt_store_barrier(int use_nt) {
#if defined(__aarch64__)
    if (use_nt) {
        __asm__ volatile("dmb ishst" ::: "memory");
    }
#else
    (void)use_nt;
#endif
}

struct CopyPool {
    int nthreads = 0;
    std::vector<pthread_t> tids;
    std::vector<int> cpus;
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t cv_go = PTHREAD_COND_INITIALIZER;
    pthread_cond_t cv_done = PTHREAD_COND_INITIALIZER;
    int gen = 0;
    int remaining = 0;
    bool stop = false;

    int mode = 0;  // 0 = contiguous layer, 1 = TP-sharded layer
    uint8_t *b13 = nullptr;
    uint8_t *b2 = nullptr;
    const uint8_t *gate = nullptr;
    const uint8_t *up = nullptr;
    const uint8_t *down = nullptr;
    int E = 0;
    size_t half_e = 0;           // dst gate/up bytes per expert (local shard)
    size_t src_gate_stride = 0;  // src gate/up bytes per expert (full)
    size_t src_gate_offset = 0;  // byte offset inside each expert for this TP rank
    size_t down_bytes = 0;       // mode 0: total down bytes
    size_t down_rows = 0;        // mode 1: E * H rows
    size_t down_src_row = 0;     // mode 1: full src row bytes (e.g. 1088)
    size_t down_dst_row = 0;     // mode 1: local dst row bytes (e.g. 544)
    size_t down_src_offset = 0;  // mode 1: byte offset inside each down row (e.g. rank * 544)
    int use_nt = 1;
};

struct WorkerArg {
    CopyPool *pool;
    int idx;
};

static void *worker_main(void *raw) {
    WorkerArg *wa = static_cast<WorkerArg *>(raw);
    CopyPool *p = wa->pool;
    const int k = wa->idx;
    const int cpu = p->cpus[k];
    delete wa;

    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

    int my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->gen == my_gen) {
            pthread_cond_wait(&p->cv_go, &p->mu);
        }
        if (p->stop) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        my_gen = p->gen;
        const int mode = p->mode;
        uint8_t *b13 = p->b13;
        uint8_t *b2 = p->b2;
        const uint8_t *gate = p->gate;
        const uint8_t *up = p->up;
        const uint8_t *down = p->down;
        const int E = p->E;
        const int n = p->nthreads;
        const int nt = p->use_nt;
        const size_t half_e = p->half_e;
        const size_t src_gate_stride = p->src_gate_stride;
        const size_t src_gate_offset = p->src_gate_offset;
        const size_t down_bytes = p->down_bytes;
        const size_t down_rows = p->down_rows;
        const size_t down_src_row = p->down_src_row;
        const size_t down_dst_row = p->down_dst_row;
        const size_t down_src_offset = p->down_src_offset;
        pthread_mutex_unlock(&p->mu);

        const int e0 = E * k / n;
        const int e1 = E * (k + 1) / n;
        const size_t full_e = 2 * half_e;
        if (mode == 0) {
            for (int e = e0; e < e1; e++) {
                uint8_t *d = b13 + static_cast<size_t>(e) * full_e;
                const uint8_t *g = gate + static_cast<size_t>(e) * half_e;
                const uint8_t *u = up + static_cast<size_t>(e) * half_e;
                copy_bytes_nobarrier(d, g, half_e, nt);
                copy_bytes_nobarrier(d + half_e, u, half_e, nt);
            }
            const size_t d0 = (down_bytes * static_cast<size_t>(k) / static_cast<size_t>(n)) & ~63ULL;
            const size_t d1 = (k == n - 1)
                ? down_bytes
                : ((down_bytes * static_cast<size_t>(k + 1) / static_cast<size_t>(n)) & ~63ULL);
            if (d1 > d0) {
                copy_bytes_nobarrier(b2 + d0, down + d0, d1 - d0, nt);
            }
        } else {
            for (int e = e0; e < e1; e++) {
                uint8_t *d = b13 + static_cast<size_t>(e) * full_e;
                const uint8_t *g = gate + static_cast<size_t>(e) * src_gate_stride + src_gate_offset;
                const uint8_t *u = up + static_cast<size_t>(e) * src_gate_stride + src_gate_offset;
                copy_bytes_nobarrier(d, g, half_e, nt);
                copy_bytes_nobarrier(d + half_e, u, half_e, nt);
            }
            const size_t r0 = down_rows * static_cast<size_t>(k) / static_cast<size_t>(n);
            const size_t r1 = down_rows * static_cast<size_t>(k + 1) / static_cast<size_t>(n);
            for (size_t r = r0; r < r1; r++) {
                uint8_t *d = b2 + r * down_dst_row;
                const uint8_t *s = down + r * down_src_row + down_src_offset;
                copy_bytes_nobarrier(d, s, down_dst_row, nt);
            }
        }
        nt_store_barrier(nt);

        pthread_mutex_lock(&p->mu);
        if (--p->remaining == 0) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return nullptr;
}

}  // namespace

extern "C" void *kt_copy_pool_create(int nthreads, const int *cpus) {
    if (nthreads <= 0) return nullptr;
    CopyPool *p = new CopyPool();
    p->nthreads = nthreads;
    p->tids.resize(nthreads);
    p->cpus.resize(nthreads);
    for (int k = 0; k < nthreads; k++) {
        p->cpus[k] = cpus ? cpus[k] : -1;
        pthread_create(&p->tids[k], nullptr, worker_main, new WorkerArg{p, k});
    }
    return p;
}

extern "C" void kt_copy_pool_copy_layer(
    void *handle,
    uint8_t *b13,
    uint8_t *b2,
    const uint8_t *gate,
    const uint8_t *up,
    const uint8_t *down,
    int E,
    size_t half_e,
    size_t down_bytes,
    int use_nt)
{
    CopyPool *p = static_cast<CopyPool *>(handle);
    pthread_mutex_lock(&p->mu);
    p->mode = 0;
    p->b13 = b13;
    p->b2 = b2;
    p->gate = gate;
    p->up = up;
    p->down = down;
    p->E = E;
    p->half_e = half_e;
    p->down_bytes = down_bytes;
    p->use_nt = use_nt;
    p->remaining = p->nthreads;
    p->gen++;
    pthread_cond_broadcast(&p->cv_go);
    while (p->remaining > 0) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

extern "C" void kt_copy_pool_copy_layer_tp(
    void *handle,
    uint8_t *b13,
    uint8_t *b2,
    const uint8_t *gate,
    const uint8_t *up,
    const uint8_t *down,
    int E,
    size_t dst_half_e,
    size_t src_gate_stride,
    size_t src_gate_offset,
    size_t down_rows,
    size_t down_src_row,
    size_t down_dst_row,
    size_t down_src_offset,
    int use_nt)
{
    CopyPool *p = static_cast<CopyPool *>(handle);
    pthread_mutex_lock(&p->mu);
    p->mode = 1;
    p->b13 = b13;
    p->b2 = b2;
    p->gate = gate;
    p->up = up;
    p->down = down;
    p->E = E;
    p->half_e = dst_half_e;
    p->src_gate_stride = src_gate_stride;
    p->src_gate_offset = src_gate_offset;
    p->down_rows = down_rows;
    p->down_src_row = down_src_row;
    p->down_dst_row = down_dst_row;
    p->down_src_offset = down_src_offset;
    p->use_nt = use_nt;
    p->remaining = p->nthreads;
    p->gen++;
    pthread_cond_broadcast(&p->cv_go);
    while (p->remaining > 0) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

extern "C" void kt_copy_pool_destroy(void *handle) {
    if (!handle) return;
    CopyPool *p = static_cast<CopyPool *>(handle);
    pthread_mutex_lock(&p->mu);
    p->stop = true;
    pthread_cond_broadcast(&p->cv_go);
    pthread_mutex_unlock(&p->mu);
    for (pthread_t t : p->tids) {
        pthread_join(t, nullptr);
    }
    delete p;
}
