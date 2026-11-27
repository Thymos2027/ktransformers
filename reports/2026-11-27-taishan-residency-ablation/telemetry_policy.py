"""Read-only fallback when an existing cooling service publishes an old sample."""
import datetime as dt
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def read_command(alias, command):
    start = time.time()
    result = subprocess.run(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o',
        'ConnectTimeout=5', '-o', 'ConnectionAttempts=1', '-o', 'ServerAliveInterval=5',
        '-o', 'ServerAliveCountMax=1', alias, command], stdin=subprocess.DEVNULL,
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=12,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError(f'Read-only telemetry failed: {alias}: {result.stderr[-250:]}')
    return result.stdout, start, time.time()


def direct_sample():
    with ThreadPoolExecutor(max_workers=2) as pool:
        npu = pool.submit(read_command, 'taishan', 'npu-smi info')
        bmc = pool.submit(read_command, 'taishan-ibmc', 'ipmcget -t sensor -d list')
        npu_text, npu_start, npu_end = npu.result()
        sensor_text, bmc_start, bmc_end = bmc.result()
    cards = {n:dict(health=h,power_w=float(p),temperature_c=int(t)) for n,h,p,t in
        re.findall(r'\|\s*(\d+)\s+910B4-1\s*\|\s*(\w+)\s*\|\s*([\d.]+)\s+(\d+)\s+', npu_text)}
    fans = {name:float(rpm) for name,rpm in re.findall(
        r'(?m)^\s*0x[0-9a-f]+\s*\|\s*(FAN[1-4] Speed)\s*\|\s*([\d.]+)',sensor_text)}
    return dict(cards=cards,fans=fans,sampled_at=min(npu_start,bmc_start),
        acquisition_seconds=max(npu_end,bmc_end)-min(npu_start,bmc_start),
        npu_raw=npu_text,fan_raw=sensor_text,telemetry_source='direct_read_only_fallback')


def sample_from_service(value, fallback=direct_sample, now=None):
    current = now or utc_now()
    sample_at = dt.datetime.fromisoformat(value['sample']['timestamp_utc'])
    age = (current-sample_at).total_seconds()
    if (value['status'] != 'running' or not value['sample_valid'] or
            value.get('controls_workloads') is not False or age < 0):
        raise RuntimeError(f'Cooling service invalid: state={value.get("status")}, valid={value.get("sample_valid")}')
    if age < 30:
        reading = dict(cards=value['sample']['npus'], fans=value['sample']['fans_rpm'],
                       sampled_at=sample_at.timestamp(),telemetry_source='existing_service')
    elif age < 60:
        # Never pretend the cached timestamp is fresh. Acquire both devices and
        # fan speeds independently; do not change the existing fan controller.
        reading = fallback()
        if not 0 <= current.timestamp()-reading['sampled_at'] < 30:
            # An injected clock may predate acquisition; real reads are checked
            # against the clock after acquisition instead.
            if now is not None or not 0 <= time.time()-reading['sampled_at'] < 30:
                raise RuntimeError('Direct safety sample is stale or in the future')
    else:
        raise RuntimeError(f'Cooling service has not published for {age:.1f}s; refusing to continue')
    if (set(reading['cards']) != {'2','5'} or len(reading['fans']) != 4 or
            min(reading['fans'].values()) < 4500):
        raise RuntimeError('Cooling telemetry missing a device/fan or fan speed below 4500 RPM')
    reading.update(at=current.isoformat(), service_sample_age_seconds=age,
                   cooling_pid=value['pid'], fan_target=value.get('target'))
    return reading
