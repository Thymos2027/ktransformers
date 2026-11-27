"""Local and pre-launch unit tests for Step 0 critical-path profiling."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import kt_step0_profile as profiler
import prefill_gate
import prepare_candidate
import analyze_results


class DummyArray:
    """Minimal numpy-like array so unit tests run even without numpy installed."""

    def __init__(self, data):
        self._data = list(data)
        self.shape = (len(self._data),)

    def __getitem__(self, idx):
        if isinstance(idx, DummyArray):
            return DummyArray([self._data[i] for i in idx._data])
        return self._data[idx]

    def sum(self):
        return sum(1 if x else 0 for x in self._data)


class TestStep0Profiler(unittest.TestCase):
    def test_miss_buckets_and_layer_periods(self):
        prof = profiler.RequestProfile(serial=1, prompt_tokens=1024, num_layers=3)
        mask = DummyArray([i < 32 for i in range(256)])

        # Token 1: layer 0 (0 misses, 200us), layer 1 (2 misses, 500us), layer 2 (6 misses, 1200us)
        prof.record_callback(0, 1_000_000, 1_200_000, DummyArray([0, 1, 2, 3, 4, 5]), mask)
        prof.record_callback(1, 1_600_000, 2_100_000, DummyArray([0, 1, 2, 3, 40, 50]), mask)
        prof.record_callback(2, 2_400_000, 3_600_000, DummyArray([40, 41, 42, 43, 44, 45]), mask)
        # Token 2: layer 0 starts at 4_500_000 -> inter_token_gap = 900us, token_period = 3500us
        prof.record_callback(0, 4_500_000, 4_700_000, DummyArray([0, 1, 2, 3, 4, 5]), mask)

        exported = prof.export(resident_counts=[32, 32, 32])
        dec = exported['decode']
        self.assertEqual(dec['callbacks'], 4)
        self.assertEqual(dec['total_routes'], 24)
        self.assertEqual(dec['total_hits'], 16)
        self.assertAlmostEqual(dec['hit_rate'], 16 / 24)
        self.assertEqual(dec['sync_by_misses']['0']['count'], 2)
        self.assertEqual(dec['sync_by_misses']['0']['sum_ns'], 400_000)
        self.assertEqual(dec['sync_by_misses']['2']['sum_ns'], 500_000)
        self.assertEqual(dec['sync_by_misses']['6']['sum_ns'], 1_200_000)
        # Layer 0 (0 misses) -> Layer 1 period = 600us, gap = 400us
        self.assertEqual(dec['period_by_misses']['0']['sum_ns'], 600_000)
        self.assertEqual(dec['gap_by_misses']['0']['sum_ns'], 400_000)
        # Layer 1 (2 misses) -> Layer 2 period = 800us, gap = 300us
        self.assertEqual(dec['period_by_misses']['2']['sum_ns'], 800_000)
        self.assertEqual(dec['gap_by_misses']['2']['sum_ns'], 300_000)
        # Inter-token gap & token period
        self.assertEqual(dec['inter_token_gap']['count'], 1)
        self.assertEqual(dec['inter_token_gap']['sum_ns'], 900_000)
        self.assertEqual(dec['token_period']['count'], 1)
        self.assertEqual(dec['token_period']['sum_ns'], 3_500_000)

    def test_prefill_stage_accumulation(self):
        prof = profiler.RequestProfile(serial=2, prompt_tokens=4096, num_layers=2)
        prof.record_prefill_layer(
            0,
            dict(prefetch_wait_ns=100, h2d_ns=200, ascendc_kernel_ns=300, gmm_compute_ns=400),
            start_ns=1000,
            end_ns=2200,
        )
        prof.record_prefill_layer(
            1,
            dict(prefetch_wait_ns=150, h2d_ns=250, ascendc_kernel_ns=350, gmm_compute_ns=450),
            start_ns=2500,
            end_ns=4000,
        )
        exp = prof.export()
        self.assertEqual(exp['prefill']['layers_profiled'], 2)
        self.assertEqual(exp['prefill']['span_ns'], 3000)
        self.assertEqual(exp['prefill']['stages_ns']['layer_total_ns'], 2700)
        self.assertEqual(exp['prefill']['stages_ns']['ascendc_kernel_ns'], 650)


class TestGateAndAnalysis(unittest.TestCase):
    def test_parse_kt_phase_lines_and_delta(self):
        sample = (
            '[KT_PHASE tp0] n=430 avg/layer-call: quant=10.0us gateup=100.0us down=200.0us\n'
            '[KT_PHASE tp1] n=430 avg/layer-call: quant=12.0us gateup=110.0us down=210.0us\n'
            '[KT_PHASE tp0] n=860 avg/layer-call: quant=15.0us gateup=120.0us down=220.0us\n'
            '[KT_PHASE tp1] n=860 avg/layer-call: quant=14.0us gateup=130.0us down=230.0us\n'
        )
        rows = prefill_gate.parse_kt_phase_lines(sample)
        self.assertEqual(len(rows), 4)
        delta = analyze_results.compute_kt_phase_delta(rows[:2], rows[2:])
        self.assertAlmostEqual(delta['per_tp']['tp0']['quant_us'], 20.0)
        self.assertAlmostEqual(delta['per_tp']['tp0']['gateup_us'], 140.0)
        self.assertAlmostEqual(delta['per_tp']['tp0']['down_us'], 240.0)
        self.assertEqual(delta['per_tp']['tp0']['delta_calls'], 430)
        self.assertAlmostEqual(delta['straggler_gap_us'], 16.0)

    def test_latest_kt_phase_by_tp_handles_out_of_order_duplicates(self):
        sample = (
            '[KT_PHASE tp0] n=430 avg/layer-call: quant=10.0us gateup=100.0us down=200.0us\n'
            '[KT_PHASE tp1] n=430 avg/layer-call: quant=11.0us gateup=101.0us down=201.0us\n'
            '[KT_PHASE tp2] n=430 avg/layer-call: quant=12.0us gateup=102.0us down=202.0us\n'
            '[KT_PHASE tp3] n=430 avg/layer-call: quant=13.0us gateup=103.0us down=203.0us\n'
            '[KT_PHASE tp0] n=860 avg/layer-call: quant=15.0us gateup=120.0us down=220.0us\n'
            '[KT_PHASE tp0] n=1290 avg/layer-call: quant=16.0us gateup=125.0us down=225.0us\n'
        )
        latest = prefill_gate.latest_kt_phase_by_tp(sample)
        self.assertEqual([r['tp'] for r in latest], [0, 1, 2, 3])
        self.assertEqual(latest[0]['calls'], 1290)
        self.assertEqual(latest[3]['calls'], 430)

    def test_analyze_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'profiles').mkdir()
            prof = profiler.RequestProfile(serial=1, prompt_tokens=1024, num_layers=43)
            mask = DummyArray([i < 32 for i in range(256)])
            for layer in range(43):
                prof.record_prefill_layer(
                    layer,
                    dict(prefetch_wait_ns=1_000_000, h2d_ns=2_000_000, ascendc_kernel_ns=3_000_000, gmm_compute_ns=4_000_000),
                    start_ns=layer * 12_000_000,
                    end_ns=layer * 12_000_000 + 11_000_000,
                )
            for layer in range(43):
                ids = DummyArray([0, 1, 2, 3, 4, 5]) if layer % 2 == 0 else DummyArray([0, 1, 40, 41, 42, 43])
                prof.record_callback(layer, layer * 1_000_000, layer * 1_000_000 + 400_000, ids, mask)
            (root / 'profiles' / 'request-0001.json').write_text(
                json.dumps(prof.export(resident_counts=[32] * 43)), encoding='utf-8'
            )
            base_row = dict(
                case='prefill_1024',
                iteration=1,
                kind='formal',
                output_ids=[10, 20, 30],
                ttft_seconds=20.0,
                server_prefill_seconds=19.8,
                tpot_ms=56.0,
                decode_tokens_per_second=17.85,
                total_seconds=76.0,
            )
            clean_row = dict(base_row, phase='clean')
            prof_row = dict(
                base_row,
                phase='profile',
                ttft_seconds=20.5,
                server_prefill_seconds=20.3,
                tpot_ms=56.8,
                total_seconds=77.3,
                profile_file='profiles/request-0001.json',
                kt_phase_before=[dict(tp=i, calls=430, quant_us=10.0, gateup_us=100.0, down_us=200.0) for i in range(4)],
                kt_phase_after=[dict(tp=i, calls=860, quant_us=12.0, gateup_us=110.0, down_us=210.0) for i in range(4)],
            )
            (root / 'requests.jsonl').write_text(
                json.dumps(clean_row) + '\n' + json.dumps(prof_row) + '\n', encoding='utf-8'
            )
            res = analyze_results.analyze_run(root)
            self.assertTrue(res['parity']['passed'])
            c = res['cases']['prefill_1024']
            self.assertAlmostEqual(c['instrumentation_overhead']['tpot_delta_ms'], 0.8)
            self.assertEqual(c['breakdown']['decode']['miss_buckets']['0']['count'], 22)
            self.assertEqual(c['breakdown']['decode']['miss_buckets']['4']['count'], 21)
            self.assertEqual(len(c['breakdown']['decode']['kt_phase_cpp']), 1)

    def test_parity_mismatch_raises(self):
        clean = [dict(case='prefill_1024', iteration=1, output_ids=[1, 2, 3])]
        prof = [dict(case='prefill_1024', iteration=1, output_ids=[1, 2, 4])]
        with self.assertRaises(RuntimeError):
            prefill_gate.check_parity(clean, prof)

    def test_prepare_candidate_against_cached_pinned_sources(self):
        cache_root = Path(__file__).resolve().parent.parent / '2026-11-27-taishan-prefill-resident-reuse' / '.source-cache'
        if not (cache_root / 'python/sglang/srt/layers/moe/kt_stream_prefill.py').is_file():
            self.skipTest('Local pinned SGLang source cache not present on remote host')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'sglang'
            for rel, expected in prepare_candidate.IDENTITIES.items():
                src = cache_root / rel
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                data = src.read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
                dst.write_bytes(data)
            prepare_candidate.main(root)
            cand = json.loads((Path(tmp) / 'candidate.json').read_text(encoding='utf-8'))
            self.assertEqual(len(cand['after']), 4)
            self.assertTrue((root / 'python/sglang/srt/layers/moe/kt_step0_profile.py').is_file())


if __name__ == '__main__':
    unittest.main()
