"""Unit tests for Decode Direction 1 ABBA gating and candidate patching (pure stdlib)."""
import json
import unittest

import decode_gate
import prepare_candidate


class TestDecodeD1(unittest.TestCase):
    def test_patch_kt_ep_wrapper(self):
        sample = (
            '_KT_SIDE_STREAM = os.environ.get("KT_SIDE_STREAM", "") == "1"\n'
            'def f(self, hidden_states, topk_ids, topk_weights, stream, stream_handle):\n'
            '        self.wrapper.copy_inputs_to_cpu_buffers(hidden_states, topk_ids, topk_weights)\n'
            '        torch_npu.npu._launch_host_func(\n'
            '            stream,\n'
            '            _kt_npu_graph_host_forward,\n'
            '            (self.wrapper, hidden_states, stream_handle),\n'
            '        )\n'
            '        self._ascend_pending_join = (join_event, side_stream, compute_stream)\n'
        )
        out = prepare_candidate.patched('kt_ep_wrapper.py', sample)
        self.assertIn('_KT_DECODE_FAST_CB', out)
        self.assertIn('launch_pinned_forward_direct_ascend', out)
        self.assertIn('[KT FAST CB AUDIT]', out)
        self.assertIn('[KT SIDE AUDIT]', out)
        compile(out, 'kt_ep_wrapper.py', 'exec')

    def test_startup_audit_opt_and_base(self):
        base_cfg = dict(
            DECODE_D1_PHASE='base0',
            KT_PREFILL_STREAM='1',
            KT_DYNAMIC_RESIDENT='1',
            KT_SIDE_STREAM='1',
            KT_MXFP4_DEPOOL='1',
            KT_MXFP4_GGUF_DEDUP='1',
            KT_STREAM_WARMUP='0',
            KT_DECODE_RESIDENCY='0',
            KT_DECODE_FAST_CB='0',
            TASK_QUEUE_ENABLE='1',
        )
        markers = (
            'tp_size=1 ep_size=1 kt_num_gpu_experts=32 kt_cpuinfer=96 kt_threadpool_count=4 '
            'max_running_requests=1 max_total_tokens=16384 chunked_prefill_size=8192 '
            'Capture target decode NPU graph end\n'
        )
        side_lines = ''.join(f'[KT SIDE AUDIT] layer={i} forked=True\n' for i in range(43))
        fast_lines = ''.join(f'[KT FAST CB AUDIT] layer={i} direct_cpp=True\n' for i in range(43))

        base_log = f'[DECODE_D1 CONFIG] {json.dumps(base_cfg)}\n' + markers + side_lines
        res_base = decode_gate.startup(base_log, 'base0')
        self.assertTrue(res_base['passed'])
        self.assertEqual(res_base['fast_cb_layers'], 0)

        with self.assertRaises(RuntimeError):
            decode_gate.startup(base_log + fast_lines, 'base0')

        opt_cfg = dict(base_cfg, DECODE_D1_PHASE='opt0', KT_DECODE_FAST_CB='1')
        opt_log = f'[DECODE_D1 CONFIG] {json.dumps(opt_cfg)}\n' + markers + side_lines + fast_lines
        res_opt = decode_gate.startup(opt_log, 'opt0')
        self.assertTrue(res_opt['passed'])
        self.assertEqual(res_opt['fast_cb_layers'], 43)

        with self.assertRaises(RuntimeError):
            decode_gate.startup(f'[DECODE_D1 CONFIG] {json.dumps(opt_cfg)}\n' + markers + side_lines, 'opt0')

    def test_parity_check(self):
        rows = [
            dict(phase='base0', case='prefill_1024', output_tokens=1000, iteration=0, output_ids=[1, 2, 3]),
            dict(phase='opt0', case='prefill_1024', output_tokens=1000, iteration=0, output_ids=[1, 2, 3]),
        ]
        self.assertTrue(decode_gate.check_parity(rows)['passed'])
        rows.append(dict(phase='opt1', case='prefill_1024', output_tokens=1000, iteration=0, output_ids=[1, 9, 3]))
        with self.assertRaises(RuntimeError):
            decode_gate.check_parity(rows)


if __name__ == '__main__':
    unittest.main()
