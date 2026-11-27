import json
from pathlib import Path
import tempfile
import unittest

from status_io import atomic_json


class StatusIO(unittest.TestCase):
    def test_reader_contention_preserves_old_json_then_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'status.json';path.write_text('{"phase":"old"}')
            attempts=[]
            def replace(source,target):
                attempts.append(1)
                self.assertEqual(json.loads(path.read_text()),{'phase':'old'})
                if len(attempts)<3:
                    raise PermissionError('reader holds destination')
                source.replace(target)
            atomic_json(path,{'phase':'new'},replace=replace,sleep=lambda _:None)
            self.assertEqual(len(attempts),3)
            self.assertEqual(json.loads(path.read_text()),{'phase':'new'})
            self.assertEqual(list(Path(directory).glob('*.tmp')),[])

    def test_persistent_denial_is_bounded_and_does_not_truncate_status(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'status.json';path.write_text('{"phase":"old"}')
            def denied(*args):raise PermissionError('persistent denial')
            with self.assertRaises(PermissionError):
                atomic_json(path,{'phase':'new'},timeout=0,replace=denied)
            self.assertEqual(json.loads(path.read_text()),{'phase':'old'})
            self.assertEqual(list(Path(directory).glob('*.tmp')),[])

    def test_other_errors_are_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            def broken(*args):raise OSError('disk failure')
            with self.assertRaisesRegex(OSError,'disk failure'):
                atomic_json(Path(directory)/'status.json',{},replace=broken)


if __name__=='__main__':unittest.main()
