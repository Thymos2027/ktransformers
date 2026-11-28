"""Unit tests for Streaming Prefill optimization patcher, gate, and analyzer."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import analyze_results
import prefill_gate
import prepare_candidate


class TestPrefillOpt(unittest.TestCase):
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
            self.assertTrue((root / 'python/sglang/srt/layers/moe/kt_prefill_opt.py').is_file())
            self.assertTrue((root / 'python/sglang/srt/layers/moe/mxfp4_fused_fast.cpp').is_file())

    def test_parity_pass_and_fail(self):
        rows = [
            dict(phase='base0', case='prefill_1024', output_tokens=64, iteration=1, output_ids=[1, 2, 3]),
            dict(phase='opt0', case='prefill_1024', output_tokens=64, iteration=1, output_ids=[1, 2, 3]),
        ]
        res = prefill_gate.check_parity(rows)
        self.assertTrue(res['passed'])
        self.assertEqual(res['checked_requests'], 2)

        rows[1]['output_ids'] = [1, 9, 3]
        with self.assertRaises(RuntimeError):
            prefill_gate.check_parity(rows)

    def test_analyze_run_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'prefill-opt-hardware-gate.json').write_text(
                json.dumps(dict(passed=True, ref_layer_ms=420.0, opt_layer_ms=160.0, layer_speedup=2.625)),
                encoding='utf-8',
            )
            rows = []
            for p, ttft in (('base0', 19.5), ('opt0', 8.5), ('opt1', 8.6), ('base1', 19.7)):
                rows.append(dict(
                    phase=p, arm='opt' if p.startswith('opt') else 'base',
                    case='prefill_4096', output_tokens=64, iteration=1, kind='formal',
                    output_ids=[10, 20, 30], ttft_seconds=ttft, server_prefill_seconds=ttft - 0.01,
                    server_prefill_tokens_per_second=4096.0 / (ttft - 0.01),
                    tpot_ms=58.0, decode_tokens_per_second=17.24, total_seconds=ttft + 3.7,
                ))
            (root / 'requests.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            out = analyze_results.analyze_run(root)
            self.assertTrue(out['parity']['passed'])
            c = out['comparisons']['prefill_4096_out64']
            self.assertAlmostEqual(c['summary_delta']['ttft_delta_s'], -11.05, places=2)
            self.assertGreater(c['summary_delta']['prefill_speedup'], 2.2)


if __name__ == '__main__':
    unittest.main()
