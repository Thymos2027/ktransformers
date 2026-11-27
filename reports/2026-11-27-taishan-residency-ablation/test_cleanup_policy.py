import copy
import unittest
from cleanup_policy import await_cleanup, is_clean


def snapshot(state='exited', idle=True, port=False, original='false'):
    return dict(states={'owned':dict(Status=state, Running=state=='running',
                                    Pid=123 if state=='running' else 0, Dead=False)},
                npu_idle=idle, port_open=port, original_running=original)


class Cleanup(unittest.TestCase):
    def wait(self, snapshots, timeout=60):
        now = [0]
        cursor = [0]
        def inspect():
            item = snapshots[min(cursor[0], len(snapshots)-1)]
            cursor[0] += 1
            return copy.deepcopy(item)
        def pause(seconds):
            now[0] += seconds
        return await_cleanup(inspect, timeout=timeout, clock=lambda:now[0], pause=pause)

    def test_delayed_zombie_exit_refreshes_container_state(self):
        result = self.wait([snapshot('running')]*12+[snapshot()]*2)
        self.assertTrue(result['passed'])
        self.assertEqual(result['history'][-1]['elapsed_seconds'], 39)
        self.assertEqual(result['states']['owned']['Pid'], 0)

    def test_idle_npu_alone_does_not_pass(self):
        self.assertFalse(self.wait([snapshot('running')], timeout=6)['passed'])

    def test_cleanup_requires_all_resources(self):
        for item in (snapshot(idle=False), snapshot(port=True), snapshot(original='true')):
            self.assertFalse(is_clean(item))

    def test_transient_ready_state_is_not_accepted(self):
        result = self.wait([snapshot(), snapshot('running'), snapshot(), snapshot()])
        self.assertTrue(result['passed'])
        self.assertEqual(len(result['history']), 4)

    def test_inspection_failure_is_not_treated_as_absence(self):
        item = snapshot()
        item['inspection_errors'] = ['docker unavailable']
        self.assertFalse(self.wait([item], timeout=3)['passed'])

    def test_missing_uncreated_owned_container_is_allowed(self):
        item = snapshot()
        item['states']['uncreated'] = None
        self.assertTrue(self.wait([item, item])['passed'])


if __name__ == '__main__':
    unittest.main()
