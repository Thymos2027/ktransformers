/*
 * stream_kunpeng.c — Kunpeng 920 DDR4 Sustainable Bandwidth Benchmark
 *
 * 1) Standard McCalpin STREAM kernels (Copy / Scale / Add / Triad) in FP64.
 * 2) Pure Read-Only streaming kernel (directly comparable to MXFP4 GEMV weight reads).
 *
 * Uses parallel first-touch initialization so pages land on the bound NUMA node(s)
 * when launched with `numactl --cpunodebind=... --membind=...`.
 *
 * Compile on taishan (ARM64 Kunpeng 920):
 *   gcc -O3 -mcpu=native -fopenmp -DSTREAM_ARRAY_SIZE=40000000 stream_kunpeng.c -o stream_kunpeng
 */

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef STREAM_ARRAY_SIZE
#define STREAM_ARRAY_SIZE 40000000L /* 40M doubles = 320 MB/array (~10x 32 MB L3/NUMA) */
#endif

#ifndef NTIMES
#define NTIMES 15
#endif

static double *a, *b, *c;

static double min_val(const double *arr, int n) {
    double m = arr[1]; /* skip iter 0 as warmup */
    for (int i = 2; i < n; i++) {
        if (arr[i] < m) m = arr[i];
    }
    return m;
}

static double avg_val(const double *arr, int n) {
    double s = 0.0;
    for (int i = 1; i < n; i++) s += arr[i];
    return s / (double)(n - 1);
}

int main(void) {
    const long N = STREAM_ARRAY_SIZE;
    const size_t bytes_per_arr = (size_t)N * sizeof(double);

    if (posix_memalign((void **)&a, 64, bytes_per_arr) != 0 ||
        posix_memalign((void **)&b, 64, bytes_per_arr) != 0 ||
        posix_memalign((void **)&c, 64, bytes_per_arr) != 0) {
        fprintf(stderr, "Allocation failed for %.1f MiB x 3\n", bytes_per_arr / (1024.0 * 1024.0));
        return 1;
    }

    int nthreads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        nthreads = omp_get_num_threads();
    }

    /* Parallel first-touch initialization for NUMA locality */
    #pragma omp parallel for schedule(static)
    for (long j = 0; j < N; j++) {
        a[j] = 1.0;
        b[j] = 2.0;
        c[j] = 0.0;
    }

    const double scalar = 3.0;
    double t_copy[NTIMES], t_scale[NTIMES], t_add[NTIMES], t_triad[NTIMES], t_read[NTIMES];
    volatile double read_sink = 0.0;

    for (int k = 0; k < NTIMES; k++) {
        double t0;

        /* 1. Copy: c[j] = a[j] (16 B/elem logical) */
        t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (long j = 0; j < N; j++) c[j] = a[j];
        t_copy[k] = omp_get_wtime() - t0;

        /* 2. Scale: b[j] = scalar * c[j] (16 B/elem logical) */
        t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (long j = 0; j < N; j++) b[j] = scalar * c[j];
        t_scale[k] = omp_get_wtime() - t0;

        /* 3. Add: c[j] = a[j] + b[j] (24 B/elem logical) */
        t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (long j = 0; j < N; j++) c[j] = a[j] + b[j];
        t_add[k] = omp_get_wtime() - t0;

        /* 4. Triad: a[j] = b[j] + scalar * c[j] (24 B/elem logical) */
        t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (long j = 0; j < N; j++) a[j] = b[j] + scalar * c[j];
        t_triad[k] = omp_get_wtime() - t0;

        /* 5. Read-Only: sum += a[j] + b[j] (16 B/elem pure DDR read, mirrors MXFP4 GEMV) */
        double acc = 0.0;
        t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static) reduction(+ : acc)
        for (long j = 0; j < N; j++) acc += a[j] + b[j];
        t_read[k] = omp_get_wtime() - t0;
        read_sink += acc;
    }

    const double gb_16 = (double)N * 16.0 / 1e9;
    const double gb_24 = (double)N * 24.0 / 1e9;

    printf("=========================================================================\n");
    printf("Kunpeng 920 STREAM + Read-Only Bandwidth | Threads=%d | Array=%.1f MB x3\n",
           nthreads, (double)bytes_per_arr / 1e6);
    printf("=========================================================================\n");
    printf("%-14s | %13s | %13s | %10s\n", "Kernel", "Best (GB/s)", "Avg (GB/s)", "Min (ms)");
    printf("-------------------------------------------------------------------------\n");
    printf("%-14s | %13.2f | %13.2f | %10.2f\n", "STREAM Copy",
           gb_16 / min_val(t_copy, NTIMES), gb_16 / avg_val(t_copy, NTIMES), min_val(t_copy, NTIMES) * 1e3);
    printf("%-14s | %13.2f | %13.2f | %10.2f\n", "STREAM Scale",
           gb_16 / min_val(t_scale, NTIMES), gb_16 / avg_val(t_scale, NTIMES), min_val(t_scale, NTIMES) * 1e3);
    printf("%-14s | %13.2f | %13.2f | %10.2f\n", "STREAM Add",
           gb_24 / min_val(t_add, NTIMES), gb_24 / avg_val(t_add, NTIMES), min_val(t_add, NTIMES) * 1e3);
    printf("%-14s | %13.2f | %13.2f | %10.2f\n", "STREAM Triad",
           gb_24 / min_val(t_triad, NTIMES), gb_24 / avg_val(t_triad, NTIMES), min_val(t_triad, NTIMES) * 1e3);
    printf("%-14s | %13.2f | %13.2f | %10.2f\n", "Read-Only",
           gb_16 / min_val(t_read, NTIMES), gb_16 / avg_val(t_read, NTIMES), min_val(t_read, NTIMES) * 1e3);
    printf("-------------------------------------------------------------------------\n");
    printf("Check sink (ignore): %.3e\n", read_sink);

    free(a);
    free(b);
    free(c);
    return 0;
}
