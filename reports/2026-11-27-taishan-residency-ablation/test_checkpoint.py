import unittest
from resume_checkpoint import completed_prefix


class Checkpoint(unittest.TestCase):
    def test_incomplete_load_is_not_reused(self):
        self.assertEqual(completed_prefix(['a0','o0','f0','u0','u1']),
                         ['a0','o0','f0','u0','u1'])

    def test_missing_preceding_load_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'contiguous'):
            completed_prefix(['a0','f0'])

    def test_empty_or_finished_matrix_is_not_a_resume(self):
        import prefill_gate
        for value in ([],list(prefill_gate.PHASES)):
            with self.assertRaises(ValueError):completed_prefix(value)


if __name__=='__main__':unittest.main()
