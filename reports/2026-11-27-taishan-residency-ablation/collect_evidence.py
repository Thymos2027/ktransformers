"""Retrieve bounded run evidence with detached-safe SSH and contained extraction."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile


def collect(run, remote):
    if not re.fullmatch(r'/data/deploy/dsv4-tp2-[a-z0-9-]+',remote):
        raise ValueError('Unexpected experiment directory')
    archive=run/'remote-results.tar.gz'
    with archive.open('wb') as output:
        result=subprocess.run(['ssh','-n','-T','-o','BatchMode=yes','-o','ConnectTimeout=8',
            '-o','ServerAliveInterval=5','-o','ServerAliveCountMax=1','taishan',
            f'tar -C {remote} --exclude=./sglang --exclude=./sglang-source.tar '
            '--exclude=./kernel_meta -czf - .'],stdin=subprocess.DEVNULL,stdout=output,
            stderr=subprocess.PIPE,timeout=120,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:
        raise RuntimeError('Evidence retrieval failed: '+result.stderr.decode(errors='replace')[-800:])
    destination=(run/'remote').resolve()
    destination.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            target=(destination/member.name).resolve()
            target.relative_to(destination)
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as source,target.open('wb') as output:
                output.write(source.read())
    return dict(archive_bytes=archive.stat().st_size,remote=remote,destination=str(destination))


if __name__=='__main__':
    run=Path(sys.argv[1])
    status=json.loads((run/'status.json').read_text(encoding='utf-8'))
    print(json.dumps(collect(run,status['remote'])))
