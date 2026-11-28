"""Unit tests for Prefill v4 patcher, cpulist parser, and gate."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import kt_prefill_opt
import prefill_gate
import prepare_candidate


class TestPrefillV4(unittest.TestCase):
    def test_cpulist_parser(self):
        self.assertEqual(kt_prefill_opt._parse_cpulist('64-67,96-98'), [64, 65, 66, 67, 96, 97, 98])

    def test_prepare_candidate_against_cached_pinned_sources(self):
        cache_root = Path(__file__).resolve().parent.parent / '2026-11-27-taishan-prefill-resident-reuse' / '.source-cache'
        v3_dir = Path(__file__).resolve().parent.parent / '2026-11-27-taishan-prefill-opt'
        if not (cache_root / 'python/sglang/srt/layers/moe/kt_stream_prefill.py').is_file():
            self.skipTest('Local pinned SGLang source cache not present on remote host')
        with tempfile.TemporaryDirectory() as tmp:
            # Copy mxfp4_fused_fast.cpp alongside prepare_candidate only if not already in HERE
            here_cpp = Path(__file__).resolve().parent / 'mxfp4_fused_fast.cpp'
            created = False
            if not here_cpp.exists():
                shutil.copyfile(v3_dir / 'mxfp4_fused_fast.cpp', here_cpp)
                created = True
            try:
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
                self.assertEqual(len(cand['after']), 5)
                self.assertTrue((root / 'python/sglang/srt/layers/moe/kt_host_copy.cpp').is_file())
            finally:
                if created and here_cpp.exists():
                    here_cpp.unlink()

    def test_parity_pass_and_fail(self):
        rows = [
            dict(phase='base0', case='prefill_1024', output_tokens=64, iteration=1, output_ids=[1, 2, 3]),
            dict(phase='opt0', case='prefill_1024', output_tokens=64, iteration=1, output_ids=[1, 2, 3]),
        ]
        res = prefill_gate.check_parity(rows)
        self.assertTrue(res['passed'])
        rows[1]['output_ids'] = [1, 9, 3]
        with self.assertRaises(RuntimeError):
            prefill_gate.check_parity(rows)


if __name__ == '__main__':
    unittest.main()
