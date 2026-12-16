import unittest
import trace_window as w
import timeline_analysis as a
import measure


class TimelineTests(unittest.TestCase):
    def test_all_layers(self):
        data=dict(layers=[dict(layer=i,h2d_ms=2,convert_ms=1) for i in range(43)],
                  forward_ms=150,start_ms=10,stop_ms=9000)
        self.assertEqual(a.check_events(data)['weight_pct_forward'],86)
        data['layers'].pop()
        with self.assertRaises(ValueError):
            a.check_events(data)

    def test_stage_denominator(self):
        p=dict(prompt_tokens=1024,decode=dict(callbacks=0, dispatches=0, total_routes=0, layer_routes=[0]*43, layer_sync=[dict(count=0)]*43),resident_counts=[32]*43,
               prefill=dict(layers_profiled=43,per_layer_total_ns=[1000000]*43,
                            stages_ns={k:10000000 for k in a.STAGES}))
        self.assertEqual(a.stage_metrics(p,1024,50)['weight_pct_server'],80)

        p['decode']=dict(callbacks=43,dispatches=1,total_routes=258,layer_routes=[6]*43,layer_sync=[dict(count=1)]*43)
        self.assertEqual(a.stage_metrics(p,1024,50)['weight_pct_server'],80)
        p['decode']['callbacks']=42
        with self.assertRaises(ValueError):
            a.stage_metrics(p,1024,50)

    def test_no_trace_clean(self):
        def example(): pass
        self.assertIs(w.trace_forward(example),example)
        w.mark(0,0)

    def test_wrong_order(self):
        w.active=([],[])
        try:
            with self.assertRaises(RuntimeError):
                w.mark(1,0)
        finally:
            w.active=None

    def test_export_group(self):
        from unittest.mock import patch
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)/'test_ascend_pt'
            d.mkdir()
            with patch('subprocess.run') as run, patch('os.access',return_value=False), patch('os.getgid', return_value=1000, create=True):
                a.allow_trace_reader(d.parent)
                self.assertEqual(run.call_count,2)
                for call in run.call_args_list:
                    args=call.args[0]
                    self.assertEqual(args[:4],['sudo','-n','find',str(d)])
                    self.assertIn('chgrp',args)
            with patch('subprocess.run') as run:
                a.allow_trace_reader(d.parent)
                run.assert_not_called()
