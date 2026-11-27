import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from probe_contract import validate_probe, EXTENSION_SHA
from telemetry_policy import sample_from_service

NOW = dt.datetime(2026,11,27,4,tzinfo=dt.timezone.utc)


def service(age=5):
    return dict(status='running',sample_valid=True,controls_workloads=False,pid=1,
        sample=dict(timestamp_utc=(NOW-dt.timedelta(seconds=age)).isoformat(),
                    npus={n:dict(health='OK',temperature_c=47) for n in ('2','5')},
                    fans_rpm={str(n):10000 for n in range(4)}))


class Telemetry(unittest.TestCase):
    def test_fresh_service_does_not_read_devices_twice(self):
        def unexpected():raise AssertionError('fallback should not run')
        self.assertEqual(sample_from_service(service(),unexpected,NOW)['telemetry_source'],'existing_service')

    def test_stale_cache_uses_real_new_timestamp(self):
        def fresh():return dict(cards=service()['sample']['npus'],fans=service()['sample']['fans_rpm'],
                                sampled_at=NOW.timestamp()-1,telemetry_source='direct_read_only_fallback')
        result=sample_from_service(service(35),fresh,NOW)
        self.assertEqual(result['sampled_at'],NOW.timestamp()-1)
        self.assertEqual(result['service_sample_age_seconds'],35)

    def test_old_service_cannot_be_bypassed(self):
        with self.assertRaisesRegex(RuntimeError,'not published'):
            sample_from_service(service(61),now=NOW)

    def test_degraded_service_stops(self):
        value=service();value['sample_valid']=False
        with self.assertRaises(RuntimeError):sample_from_service(value,now=NOW)

    def test_low_fan_stops_even_on_fresh_service(self):
        value=service();value['sample']['fans_rpm']['1']=4000
        with self.assertRaises(RuntimeError):sample_from_service(value,now=NOW)

    def test_fallback_failure_does_not_count_as_a_valid_sample(self):
        def broken():raise TimeoutError('SSH timeout')
        with self.assertRaises(TimeoutError):sample_from_service(service(35),broken,NOW)

    def test_fallback_must_be_fresh(self):
        def old():return dict(cards={},fans={},sampled_at=NOW.timestamp()-40)
        with self.assertRaises(RuntimeError):sample_from_service(service(35),old,NOW)


class Probe(unittest.TestCase):
    def test_telemetry_kill_is_not_reported_as_bad_converter(self):
        with self.assertRaisesRegex(RuntimeError,'interrupted by telemetry'):
            validate_probe('143','',Path('.'),True)

    def test_real_process_failure_keeps_exit_code(self):
        with self.assertRaisesRegex(RuntimeError,'exit=1'):
            validate_probe('1','',Path('.'))

    def test_success_requires_both_results(self):
        log='KT environment: '+json.dumps(dict(extension_sha256=EXTENSION_SHA))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with self.assertRaisesRegex(RuntimeError,'without its result'):
                validate_probe('0',log,root)
            for name in ('kernel-probe.json','residency-hardware-gate.json'):
                (root/name).write_text('{"passed":true}')
            self.assertTrue(validate_probe('0',log,root)['passed'])


class SSH(unittest.TestCase):
    def test_detached_ssh_never_inherits_standard_input(self):
        import ssh_transport
        import subprocess
        with patch.object(ssh_transport.subprocess,'run',return_value=SimpleNamespace(
                returncode=0,stdout='ok',stderr='')) as call:
            self.assertEqual(ssh_transport.ssh('taishan','true'),'ok')
        args,kwargs=call.call_args
        self.assertEqual(args[0][:3],['ssh','-n','-T'])
        self.assertEqual(kwargs['stdin'],subprocess.DEVNULL)
        self.assertEqual(kwargs['timeout'],20)


if __name__=='__main__':unittest.main()
