import copy
import unittest
from route_analysis import Trace, analyze


def sample(steps=999):
    trace = Trace([list(range(32)) for _ in range(43)])
    trace.inputs = list(range(steps))
    for layer in range(43):
        for _ in range(steps):
            trace.observe(layer, [0, 1, 2, 100, 101, 102])
    return trace.export(), list(range(steps+1))


class Counts(unittest.TestCase):
    def test_counts_full_history_and_tail(self):
        trace, outputs = sample()
        result = analyze(trace, outputs)
        self.assertEqual(result['full_decode']['choices'], 999*43*6)
        self.assertEqual(result['full_decode']['hit_rate'], 0.5)
        self.assertEqual(result['windows']['993-999']['choices'], 7*43*6)
        self.assertEqual(result['windows']['1-992']['choices'], 992*43*6)

    def test_one_extra_scheduled_step_is_identified(self):
        trace, _ = sample(1000)
        result = analyze(trace, list(range(1000)))
        self.assertEqual(result['extra_scheduled_steps'], 1)
        self.assertEqual(result['counted_decode_steps'], 999)

    def test_missing_callback_is_rejected(self):
        trace = Trace([list(range(32)) for _ in range(43)])
        trace.inputs = [1]
        with self.assertRaises(ValueError):
            trace.export()

    def test_wrong_history_is_rejected(self):
        trace, outputs = sample(2)
        trace['decode_input_ids'][0] = 9
        with self.assertRaises(ValueError):
            analyze(trace, outputs)

    def test_masked_ids_are_rejected(self):
        trace, outputs = sample(2)
        trace['layer_routes'][0][0][0] = -1
        with self.assertRaises(ValueError):
            analyze(trace, outputs)

    def test_wrong_resident_cardinality_is_rejected(self):
        with self.assertRaises(ValueError):
            Trace([list(range(31)) for _ in range(43)])


if __name__ == '__main__':
    unittest.main()
