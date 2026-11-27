"""Bounded retry when Windows readers briefly deny atomic status replacement."""
import json
import os
from pathlib import Path
import time
import uuid


def atomic_json(path, value, *, timeout=2, replace=os.replace, sleep=time.sleep, clock=time.monotonic):
    path=Path(path)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    deadline=clock()+timeout
    try:
        while True:
            try:
                replace(temporary,path)
                return
            except PermissionError:
                if clock()>=deadline:
                    raise
                sleep(min(.05,max(0,deadline-clock())))
    finally:
        temporary.unlink(missing_ok=True)
