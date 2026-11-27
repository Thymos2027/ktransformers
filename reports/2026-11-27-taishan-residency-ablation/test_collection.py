"""Regression for result collection from a hidden launcher with inherited input."""
import io
from pathlib import Path
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import collect_evidence


class Collection(unittest.TestCase):
    def test_detached_collection_closes_input_and_extracts_evidence(self):
        def transfer(args, **kwargs):
            self.assertEqual(args[:3], ['ssh', '-n', '-T'])
            self.assertEqual(kwargs['stdin'], subprocess.DEVNULL)
            data=b'{"phase":"complete"}\n'
            with tarfile.open(fileobj=kwargs['stdout'],mode='w:gz') as archive:
                member=tarfile.TarInfo('./status.json')
                member.size=len(data)
                archive.addfile(member,io.BytesIO(data))
            return SimpleNamespace(returncode=0,stderr=b'')
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            with patch.object(collect_evidence.subprocess,'run',side_effect=transfer):
                result=collect_evidence.collect(run,'/data/deploy/dsv4-tp2-residency-ablation-20261127-115824-ssh-input-fix')
            self.assertGreater(result['archive_bytes'],0)
            self.assertEqual((run/'remote/status.json').read_text(),'{"phase":"complete"}\n')


if __name__=='__main__':
    unittest.main()
