"""Pure bare-metal Ascend ACL PCIe & HBM bandwidth microbenchmark (STREAM-style).

Measures inside the exact TaiShan 910B4-1 container environment using raw acl.rt.memcpy_async:
  1. Single-card size sweep (NPU 2 / dev 0 and NPU 5 / dev 1):
     - Pinned (acl.rt.malloc_host): H2D, D2H, Bidirectional (2 streams simultaneous), D2D (HBM)
     - Pageable (malloc / standard host buffer): H2D, D2H
     - Sizes: 1 MiB, 4 MiB, 24 MiB (~1 W8A8 expert), 128 MiB (~1 prefill chunk),
              512 MiB, 1024 MiB (1 GiB), 1711.5 MiB (~TP2 half-layer), 3423 MB (~TP1 full-layer)
  2. Cross-Socket pinned & pageable NUMA locality test:
     - Dev 0 (Socket 0) reading Dev 1's pinned buffer (Socket 1) and vice versa
     - Dev 0 reading pageable buffer faulted on NUMA 0 (local) vs NUMA 2 (remote Socket)
  3. Dual-card concurrent PCIe H2D & D2H (two processes synchronized via Barrier):
     - 1024 MiB and 1711.5 MiB (exact TP2 half-layer) simultaneously on NPU 2 + NPU 5
"""
import ctypes
import datetime as dt
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import time

# ACL memcpy kinds
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_MEMCPY_DEVICE_TO_DEVICE = 3


def _chk(rc: int, what: str):
    if rc != 0:
        raise RuntimeError(f'{what} failed with rc={rc}')


def _bw_stats(nbytes: int, times_s: list) -> dict:
    med_s = statistics.median(times_s)
    mean_s = statistics.mean(times_s)
    min_s = min(times_s)
    max_s = max(times_s)
    return dict(
        nbytes=nbytes,
        mib=round(nbytes / (1024**2), 3),
        mb_dec=round(nbytes / 1e6, 3),
        iters=len(times_s),
        median_ms=round(med_s * 1e3, 4),
        min_ms=round(min_s * 1e3, 4),
        max_ms=round(max_s * 1e3, 4),
        # Decimal GB/s (10^9 B/s, standard PCIe & STREAM convention)
        median_gb_s=round((nbytes / 1e9) / med_s, 3),
        peak_gb_s=round((nbytes / 1e9) / min_s, 3),
        mean_gb_s=round((nbytes / 1e9) / mean_s, 3),
        # Binary GiB/s (2^30 B/s)
        median_gib_s=round((nbytes / (1024**3)) / med_s, 3),
        peak_gib_s=round((nbytes / (1024**3)) / min_s, 3),
    )


def _touch_host_ptr(ptr: int, nbytes: int, fill: int = 0x5A):
    """Fault & initialize host memory pages in chunks so OS commits physical pages."""
    buf = (ctypes.c_ubyte * nbytes).from_address(ptr)
    # memset via ctypes is fast C-level memset
    ctypes.memset(ptr, fill, nbytes)
    return buf


def _bench_one_dir(acl, dst_ptr: int, src_ptr: int, nbytes: int, kind: int, stream, warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        _chk(acl.rt.memcpy_async(dst_ptr, nbytes, src_ptr, nbytes, kind, stream), 'memcpy_async warmup')
        _chk(acl.rt.synchronize_stream(stream), 'sync warmup')
    times = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        _chk(acl.rt.memcpy_async(dst_ptr, nbytes, src_ptr, nbytes, kind, stream), 'memcpy_async')
        _chk(acl.rt.synchronize_stream(stream), 'sync')
        times.append((time.perf_counter_ns() - t0) * 1e-9)
    return _bw_stats(nbytes, times)


def _bench_bidir(acl, d_in: int, h_src: int, h_dst: int, d_out: int, nbytes: int, s_h2d, s_d2h, warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        _chk(acl.rt.memcpy_async(d_in, nbytes, h_src, nbytes, ACL_MEMCPY_HOST_TO_DEVICE, s_h2d), 'bidir h2d w')
        _chk(acl.rt.memcpy_async(h_dst, nbytes, d_out, nbytes, ACL_MEMCPY_DEVICE_TO_HOST, s_d2h), 'bidir d2h w')
        _chk(acl.rt.synchronize_stream(s_h2d), 'sync h2d w')
        _chk(acl.rt.synchronize_stream(s_d2h), 'sync d2h w')
    times = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        _chk(acl.rt.memcpy_async(d_in, nbytes, h_src, nbytes, ACL_MEMCPY_HOST_TO_DEVICE, s_h2d), 'bidir h2d')
        _chk(acl.rt.memcpy_async(h_dst, nbytes, d_out, nbytes, ACL_MEMCPY_DEVICE_TO_HOST, s_d2h), 'bidir d2h')
        _chk(acl.rt.synchronize_stream(s_h2d), 'sync h2d')
        _chk(acl.rt.synchronize_stream(s_d2h), 'sync d2h')
        times.append((time.perf_counter_ns() - t0) * 1e-9)
    # Total bidirectional bytes = 2 * nbytes (H2D + D2H combined)
    st = _bw_stats(2 * nbytes, times)
    st['per_dir_nbytes'] = nbytes
    return st


def run_single_card_suite(dev_id: int, cpu_affinity: list, out_q: mp.Queue):
    os.sched_setaffinity(0, set(cpu_affinity))
    import acl
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(dev_id)
    _chk(acl.rt.set_device(dev_id), f'set_device({dev_id})')

    s1, rc = acl.rt.create_stream()
    _chk(rc, 'create_stream 1')
    s2, rc = acl.rt.create_stream()
    _chk(rc, 'create_stream 2')

    # Exact sizes matching STREAM + DSV4 workloads
    sizes = [
        ('1MiB', 1 * 1024 * 1024, 5, 30),
        ('4MiB', 4 * 1024 * 1024, 5, 30),
        ('24MiB_1expert', int(24.03125 * 1024 * 1024), 5, 30),
        ('128MiB_chunk', 128 * 1024 * 1024, 5, 25),
        ('512MiB', 512 * 1024 * 1024, 5, 20),
        ('1024MiB_1GiB', 1024 * 1024 * 1024, 5, 20),
        ('1711MB_tp2_half_layer', 1_711_500_000, 3, 15),
        ('3423MB_tp1_full_layer', 3_423_000_000, 3, 12),
    ]
    max_bytes = max(s[1] for s in sizes)
    max_bidir = 1024 * 1024 * 1024

    # Allocate pinned host (2 buffers: max_bytes and max_bidir) & device buffers
    h_pin_a, rc = acl.rt.malloc_host(max_bytes)
    _chk(rc, 'malloc_host a')
    h_pin_b, rc = acl.rt.malloc_host(max_bidir)
    _chk(rc, 'malloc_host b')
    _touch_host_ptr(h_pin_a, max_bytes, 0x3C)
    _touch_host_ptr(h_pin_b, max_bidir, 0xA5)

    # Allocate device buffers via torch.empty on NPU (clean 64B-aligned HBM)
    d_buf_a = torch.empty((max_bytes,), dtype=torch.uint8, device=f'npu:{dev_id}')
    d_buf_b = torch.empty((max_bidir,), dtype=torch.uint8, device=f'npu:{dev_id}')
    d_ptr_a = int(d_buf_a.data_ptr())
    d_ptr_b = int(d_buf_b.data_ptr())

    # Allocate pageable host buffer via torch.empty on CPU (faulted on local NUMA via sched_setaffinity)
    h_page_t = torch.empty((max_bytes,), dtype=torch.uint8, pin_memory=False)
    h_page_t.fill_(0x5A)
    h_page_ptr = int(h_page_t.data_ptr())

    results = dict(dev_id=dev_id, cpu_affinity=cpu_affinity, pinned={}, pageable={}, bidir={}, d2d_hbm={})
    for name, nb, w, it in sizes:
        h2d_p = _bench_one_dir(acl, d_ptr_a, h_pin_a, nb, ACL_MEMCPY_HOST_TO_DEVICE, s1, w, it)
        d2h_p = _bench_one_dir(acl, h_pin_a, d_ptr_a, nb, ACL_MEMCPY_DEVICE_TO_HOST, s1, w, it)
        results['pinned'][name] = dict(h2d=h2d_p, d2h=d2h_p)

        h2d_pg = _bench_one_dir(acl, d_ptr_a, h_page_ptr, nb, ACL_MEMCPY_HOST_TO_DEVICE, s1, w, it)
        d2h_pg = _bench_one_dir(acl, h_page_ptr, d_ptr_a, nb, ACL_MEMCPY_DEVICE_TO_HOST, s1, w, it)
        results['pageable'][name] = dict(h2d=h2d_pg, d2h=d2h_pg)

        if nb <= max_bidir:
            bi = _bench_bidir(acl, d_ptr_a, h_pin_a, h_pin_b, d_ptr_b, nb, s1, s2, w, it)
            results['bidir'][name] = bi
            if nb in (128 * 1024 * 1024, 512 * 1024 * 1024, 1024 * 1024 * 1024):
                d2d = _bench_one_dir(acl, d_ptr_a, d_ptr_b, nb, ACL_MEMCPY_DEVICE_TO_DEVICE, s1, w, it)
                results['d2d_hbm'][name] = d2d

        print(
            f'[DEV {dev_id}] {name:22s} | pin H2D={h2d_p["median_gb_s"]:6.2f} (pk {h2d_p["peak_gb_s"]:6.2f}) '
            f'D2H={d2h_p["median_gb_s"]:6.2f} | page H2D={h2d_pg["median_gb_s"]:6.2f} D2H={d2h_pg["median_gb_s"]:6.2f}'
            + (f' | bidir={results["bidir"][name]["median_gb_s"]:6.2f}' if name in results['bidir'] else '')
            + (f' | d2d={results["d2d_hbm"][name]["median_gb_s"]:7.1f}' if name in results['d2d_hbm'] else '')
            + ' GB/s',
            flush=True,
        )

    _chk(acl.rt.free_host(h_pin_a), 'free_host a')
    _chk(acl.rt.free_host(h_pin_b), 'free_host b')
    _chk(acl.rt.destroy_stream(s1), 'destroy s1')
    _chk(acl.rt.destroy_stream(s2), 'destroy s2')
    out_q.put(results)


def run_numa_locality_suite(out_q: mp.Queue):
    """Test local-Socket vs cross-Socket host memory transfers for both pinned (dev0 vs dev1) and pageable (libnuma)."""
    import acl
    import torch
    import torch_npu  # noqa: F401

    nb = 1024 * 1024 * 1024  # 1 GiB
    w, it = 5, 20

    # 1. Cross-Socket pinned test: allocate pinned buffer on dev 0 (Socket 0) and on dev 1 (Socket 1)
    torch.npu.set_device(0)
    _chk(acl.rt.set_device(0), 'set_device 0')
    s0, rc = acl.rt.create_stream()
    _chk(rc, 'stream 0')
    d0 = torch.empty((nb,), dtype=torch.uint8, device='npu:0')
    h_pin_dev0, rc = acl.rt.malloc_host(nb)
    _chk(rc, 'malloc_host dev0')
    _touch_host_ptr(h_pin_dev0, nb, 0x11)

    torch.npu.set_device(1)
    _chk(acl.rt.set_device(1), 'set_device 1')
    s1, rc = acl.rt.create_stream()
    _chk(rc, 'stream 1')
    d1 = torch.empty((nb,), dtype=torch.uint8, device='npu:1')
    h_pin_dev1, rc = acl.rt.malloc_host(nb)
    _chk(rc, 'malloc_host dev1')
    _touch_host_ptr(h_pin_dev1, nb, 0x22)

    out = dict(nbytes=nb, pinned_cross_socket={}, pageable_numa={})

    # Dev 0 local pinned vs remote (dev1) pinned
    torch.npu.set_device(0)
    _chk(acl.rt.set_device(0), 'set_device 0')
    out['pinned_cross_socket']['dev0_from_dev0_pin_h2d'] = _bench_one_dir(acl, int(d0.data_ptr()), h_pin_dev0, nb, ACL_MEMCPY_HOST_TO_DEVICE, s0, w, it)
    out['pinned_cross_socket']['dev0_from_dev1_pin_h2d'] = _bench_one_dir(acl, int(d0.data_ptr()), h_pin_dev1, nb, ACL_MEMCPY_HOST_TO_DEVICE, s0, w, it)
    out['pinned_cross_socket']['dev0_to_dev0_pin_d2h'] = _bench_one_dir(acl, h_pin_dev0, int(d0.data_ptr()), nb, ACL_MEMCPY_DEVICE_TO_HOST, s0, w, it)
    out['pinned_cross_socket']['dev0_to_dev1_pin_d2h'] = _bench_one_dir(acl, h_pin_dev1, int(d0.data_ptr()), nb, ACL_MEMCPY_DEVICE_TO_HOST, s0, w, it)

    # Dev 1 local pinned vs remote (dev0) pinned
    torch.npu.set_device(1)
    _chk(acl.rt.set_device(1), 'set_device 1')
    out['pinned_cross_socket']['dev1_from_dev1_pin_h2d'] = _bench_one_dir(acl, int(d1.data_ptr()), h_pin_dev1, nb, ACL_MEMCPY_HOST_TO_DEVICE, s1, w, it)
    out['pinned_cross_socket']['dev1_from_dev0_pin_h2d'] = _bench_one_dir(acl, int(d1.data_ptr()), h_pin_dev0, nb, ACL_MEMCPY_HOST_TO_DEVICE, s1, w, it)

    # 2. Pageable NUMA 0 vs NUMA 1 vs NUMA 2 vs NUMA 3 -> Dev 0 (Socket 0 / NUMA 0)
    libnuma = ctypes.CDLL('libnuma.so.1')
    libnuma.numa_alloc_onnode.argtypes = [ctypes.c_size_t, ctypes.c_int]
    libnuma.numa_alloc_onnode.restype = ctypes.c_void_p
    libnuma.numa_free.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libnuma.numa_free.restype = None

    torch.npu.set_device(0)
    _chk(acl.rt.set_device(0), 'set_device 0')
    for node in (0, 1, 2, 3):
        ptr = libnuma.numa_alloc_onnode(nb, node)
        if not ptr:
            raise RuntimeError(f'numa_alloc_onnode({node}) failed')
        _touch_host_ptr(ptr, nb, 0x33 + node)
        st_h2d = _bench_one_dir(acl, int(d0.data_ptr()), ptr, nb, ACL_MEMCPY_HOST_TO_DEVICE, s0, w, it)
        st_d2h = _bench_one_dir(acl, ptr, int(d0.data_ptr()), nb, ACL_MEMCPY_DEVICE_TO_HOST, s0, w, it)
        out['pageable_numa'][f'dev0_numa{node}'] = dict(h2d=st_h2d, d2h=st_d2h)
        libnuma.numa_free(ptr, nb)
        print(f'[NUMA] dev0 <-> pageable NUMA {node}: H2D={st_h2d["median_gb_s"]:6.2f} D2H={st_d2h["median_gb_s"]:6.2f} GB/s', flush=True)

    for k, v in out['pinned_cross_socket'].items():
        print(f'[PIN-CROSS] {k:26s}: {v["median_gb_s"]:6.2f} GB/s (peak {v["peak_gb_s"]:6.2f})', flush=True)

    _chk(acl.rt.set_device(0), 'set_device 0 cleanup')
    _chk(acl.rt.free_host(h_pin_dev0), 'free dev0')
    _chk(acl.rt.destroy_stream(s0), 'destroy s0')
    _chk(acl.rt.set_device(1), 'set_device 1 cleanup')
    _chk(acl.rt.free_host(h_pin_dev1), 'free dev1')
    _chk(acl.rt.destroy_stream(s1), 'destroy s1')
    out_q.put(out)


def _dual_worker(dev_id: int, cpu_affinity: list, barrier: mp.Barrier, out_q: mp.Queue):
    os.sched_setaffinity(0, set(cpu_affinity))
    import acl
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(dev_id)
    _chk(acl.rt.set_device(dev_id), f'set_device {dev_id}')
    stream, rc = acl.rt.create_stream()
    _chk(rc, 'create_stream')

    cases = [
        ('1024MiB_1GiB', 1024 * 1024 * 1024, 5, 25),
        ('1711MB_tp2_half_layer', 1_711_500_000, 5, 20),
    ]
    max_b = max(c[1] for c in cases)
    h_pin, rc = acl.rt.malloc_host(max_b)
    _chk(rc, 'malloc_host')
    _touch_host_ptr(h_pin, max_b, 0x77 + dev_id)
    d_buf = torch.empty((max_b,), dtype=torch.uint8, device=f'npu:{dev_id}')
    d_ptr = int(d_buf.data_ptr())

    res = dict(dev_id=dev_id, cases={})
    for name, nb, w, it in cases:
        res['cases'][name] = {}
        for dname, kind, dst, src in (
            ('h2d', ACL_MEMCPY_HOST_TO_DEVICE, d_ptr, h_pin),
            ('d2h', ACL_MEMCPY_DEVICE_TO_HOST, h_pin, d_ptr),
        ):
            for _ in range(w):
                barrier.wait()
                _chk(acl.rt.memcpy_async(dst, nb, src, nb, kind, stream), 'w')
                _chk(acl.rt.synchronize_stream(stream), 'ws')
            times = []
            for _ in range(it):
                barrier.wait()
                t0 = time.perf_counter_ns()
                _chk(acl.rt.memcpy_async(dst, nb, src, nb, kind, stream), 'r')
                _chk(acl.rt.synchronize_stream(stream), 'rs')
                times.append((time.perf_counter_ns() - t0) * 1e-9)
            res['cases'][name][dname] = _bw_stats(nb, times)
            res['cases'][name][f'{dname}_raw_s'] = times
    _chk(acl.rt.free_host(h_pin), 'free_host')
    _chk(acl.rt.destroy_stream(stream), 'destroy_stream')
    out_q.put(res)


def main():
    out_path = Path(sys.argv[1])
    mp.set_start_method('spawn', force=True)

    summary = dict(
        measured_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        single_card={},
        numa_locality={},
        dual_concurrent={},
    )

    # 1. Single-card suites (isolated one card at a time, bound to its physical Socket)
    for dev_id, cpus, label in (
        (0, list(range(0, 32)), 'npu2_dev0_socket0'),
        (1, list(range(64, 96)), 'npu5_dev1_socket1'),
    ):
        q = mp.Queue()
        p = mp.Process(target=run_single_card_suite, args=(dev_id, cpus, q))
        p.start()
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f'Single card dev {dev_id} failed with {p.exitcode}')
        summary['single_card'][label] = q.get()

    # 2. NUMA & Cross-Socket locality suite
    q = mp.Queue()
    p = mp.Process(target=run_numa_locality_suite, args=(q,))
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f'NUMA locality suite failed with {p.exitcode}')
    summary['numa_locality'] = q.get()

    # 3. Dual-card simultaneous PCIe suite
    barrier = mp.Barrier(2)
    q = mp.Queue()
    p0 = mp.Process(target=_dual_worker, args=(0, list(range(0, 32)), barrier, q))
    p1 = mp.Process(target=_dual_worker, args=(1, list(range(64, 96)), barrier, q))
    p0.start()
    p1.start()
    w_res = [q.get(), q.get()]
    p0.join()
    p1.join()
    if p0.exitcode != 0 or p1.exitcode != 0:
        raise RuntimeError(f'Dual worker failed: {p0.exitcode}, {p1.exitcode}')
    by_dev = {r['dev_id']: r for r in w_res}

    for cname in ('1024MiB_1GiB', '1711MB_tp2_half_layer'):
        summary['dual_concurrent'][cname] = {}
        for dname in ('h2d', 'd2h'):
            r0 = by_dev[0]['cases'][cname][dname]
            r1 = by_dev[1]['cases'][cname][dname]
            raw0 = by_dev[0]['cases'][cname][f'{dname}_raw_s']
            raw1 = by_dev[1]['cases'][cname][f'{dname}_raw_s']
            # Exact synchronized wall-clock aggregate: 2 * nbytes / max(t0, t1) per iteration
            wall_s = [max(a, b) for a, b in zip(raw0, raw1)]
            agg = _bw_stats(2 * r0['nbytes'], wall_s)
            summary['dual_concurrent'][cname][dname] = dict(dev0=r0, dev1=r1, aggregate_wall=agg)
            print(
                f'[DUAL-CONC] {cname:22s} {dname.upper()}: dev0={r0["median_gb_s"]:6.2f} + dev1={r1["median_gb_s"]:6.2f} '
                f'-> agg_wall={agg["median_gb_s"]:6.2f} GB/s (peak {agg["peak_gb_s"]:6.2f} GB/s)',
                flush=True,
            )

    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[PCIE BENCH DONE] wrote {out_path}', flush=True)


if __name__ == '__main__':
    main()
