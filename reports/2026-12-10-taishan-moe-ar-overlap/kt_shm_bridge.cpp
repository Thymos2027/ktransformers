// SPDX-License-Identifier: Apache-2.0
// Lock-free POSIX /dev/shm bridge for overlapping TP2 MoE HCCL AllReduce with CPU MoE.
//
// In TP2 decode NPU graph replay:
//   - Main stream runs NPU K=64 MoE + Shared Experts + HCCL AllReduce(NPU + Shared) concurrently
//     with host CPU MoE on Rank 0's side_stream.
//   - Rank 0 side_stream C++ callback publishes the tiny CPU MoE output (e.g. 8-96 KB) to /dev/shm
//     and bumps slot->seq (release), then enqueues Rank 0 local H2D copy.
//   - Rank 1 side_stream C++ callback spin-waits slot->seq (acquire), copies 8-96 KB into Rank 1
//     pinned host staging, and enqueues Rank 1 local H2D copy.
//   - Both ranks join side_stream AFTER HCCL AllReduce and add scaled cpu_output locally.
//
// Zero Python GIL, zero dynamic allocations during replay, 100% NPU-Graph capturable.
#include <acl/acl.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr int MAX_LAYERS = 64;
constexpr size_t MAX_SLOT_BYTES = 16 * 8192 * 2;  // 256 KB/layer (covers up to qlen=16, H=8192 BF16)

struct alignas(128) ShmLayerSlot {
    std::atomic<uint64_t> seq;
    uint32_t nbytes;
    uint32_t pad;
    uint8_t data[MAX_SLOT_BYTES];
};

struct ShmRegion {
    std::atomic<uint32_t> magic;
    uint32_t pad;
    ShmLayerSlot slots[MAX_LAYERS];
};

constexpr uint32_t SHM_MAGIC = 0x4B544152U;  // "KTAR"

static ShmRegion* g_region = nullptr;
static std::string g_shm_name;
static uint64_t g_local_seq[MAX_LAYERS] = {0};

struct PublishCtx {
    int layer_idx;
    const void* src_cpu;
    size_t nbytes;
};

struct RecvCtx {
    int layer_idx;
    void* dst_cpu;
    size_t nbytes;
};

static inline void cpu_relax() {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
}

static void publish_cb(void* user_data) {
    auto* ctx = static_cast<PublishCtx*>(user_data);
    ShmLayerSlot& slot = g_region->slots[ctx->layer_idx];
    std::memcpy(slot.data, ctx->src_cpu, ctx->nbytes);
    slot.nbytes = static_cast<uint32_t>(ctx->nbytes);
    uint64_t next_s = ++g_local_seq[ctx->layer_idx];
    slot.seq.store(next_s, std::memory_order_release);
}

static void recv_cb(void* user_data) {
    auto* ctx = static_cast<RecvCtx*>(user_data);
    ShmLayerSlot& slot = g_region->slots[ctx->layer_idx];
    uint64_t target = ++g_local_seq[ctx->layer_idx];
    while (slot.seq.load(std::memory_order_acquire) < target) {
        cpu_relax();
    }
    std::memcpy(ctx->dst_cpu, slot.data, ctx->nbytes);
}

static std::mutex g_ctx_mu;
static std::vector<PublishCtx*> g_pub_store;
static std::vector<RecvCtx*> g_recv_store;

}  // namespace

extern "C" int kt_shm_init(const char* name, int is_rank0) {
    if (!name || !name[0]) return -1;
    std::string full_name = (name[0] == '/') ? std::string(name) : (std::string("/") + name);
    g_shm_name = full_name;
    std::memset(g_local_seq, 0, sizeof(g_local_seq));

    int fd = -1;
    if (is_rank0) {
        shm_unlink(full_name.c_str());
        fd = shm_open(full_name.c_str(), O_CREAT | O_RDWR | O_EXCL, 0666);
        if (fd < 0) {
            fd = shm_open(full_name.c_str(), O_CREAT | O_RDWR, 0666);
        }
        if (fd < 0) return -2;
        if (ftruncate(fd, static_cast<off_t>(sizeof(ShmRegion))) != 0) {
            close(fd);
            return -3;
        }
    } else {
        // Wait up to 30s for Rank 0 to create and initialize SHM
        for (int attempt = 0; attempt < 3000; ++attempt) {
            fd = shm_open(full_name.c_str(), O_RDWR, 0666);
            if (fd >= 0) {
                struct stat st;
                if (fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= sizeof(ShmRegion)) {
                    break;
                }
                close(fd);
                fd = -1;
            }
            usleep(10000);
        }
        if (fd < 0) return -4;
    }

    void* ptr = mmap(nullptr, sizeof(ShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) return -5;

    g_region = static_cast<ShmRegion*>(ptr);
    if (is_rank0) {
        for (int i = 0; i < MAX_LAYERS; ++i) {
            g_region->slots[i].seq.store(0, std::memory_order_relaxed);
            g_region->slots[i].nbytes = 0;
        }
        g_region->magic.store(SHM_MAGIC, std::memory_order_release);
    } else {
        for (int attempt = 0; attempt < 3000; ++attempt) {
            if (g_region->magic.load(std::memory_order_acquire) == SHM_MAGIC) {
                break;
            }
            usleep(10000);
        }
        if (g_region->magic.load(std::memory_order_acquire) != SHM_MAGIC) {
            return -6;
        }
    }
    return 0;
}

extern "C" int kt_shm_launch_publish(intptr_t stream_handle, int layer_idx, intptr_t src_cpu_ptr, size_t nbytes) {
    if (!g_region || layer_idx < 0 || layer_idx >= MAX_LAYERS || nbytes > MAX_SLOT_BYTES) return -1;
    auto* ctx = new PublishCtx{layer_idx, reinterpret_cast<const void*>(src_cpu_ptr), nbytes};
    {
        std::lock_guard<std::mutex> lk(g_ctx_mu);
        g_pub_store.push_back(ctx);
    }
    aclError err = aclrtLaunchCallback(
        publish_cb, ctx, ACL_CALLBACK_BLOCK, reinterpret_cast<aclrtStream>(stream_handle));
    return static_cast<int>(err);
}

extern "C" int kt_shm_launch_recv(intptr_t stream_handle, int layer_idx, intptr_t dst_cpu_ptr, size_t nbytes) {
    if (!g_region || layer_idx < 0 || layer_idx >= MAX_LAYERS || nbytes > MAX_SLOT_BYTES) return -1;
    auto* ctx = new RecvCtx{layer_idx, reinterpret_cast<void*>(dst_cpu_ptr), nbytes};
    {
        std::lock_guard<std::mutex> lk(g_ctx_mu);
        g_recv_store.push_back(ctx);
    }
    aclError err = aclrtLaunchCallback(
        recv_cb, ctx, ACL_CALLBACK_BLOCK, reinterpret_cast<aclrtStream>(stream_handle));
    return static_cast<int>(err);
}
