"""Wait for refreshed container, port and device state to settle together."""
import time


def is_clean(snapshot):
    states = snapshot['states'].values()
    stopped = all(state is None or (
        state.get('Status') == 'exited' and state.get('Running') is False and
        state.get('Pid') == 0 and state.get('Dead') is False) for state in states)
    return (not snapshot.get('inspection_errors') and stopped and snapshot['npu_idle']
            and not snapshot['port_open'] and snapshot['original_running'] == 'false')


def await_cleanup(inspect, timeout=180, interval=3, stable_samples=2,
                  clock=time.monotonic, pause=time.sleep):
    start = clock()
    stable = 0
    history = []
    while True:
        snapshot = inspect()
        clean = is_clean(snapshot)
        stable = stable + 1 if clean else 0
        history.append(dict(elapsed_seconds=clock()-start, states=snapshot['states'],
            npu_idle=snapshot['npu_idle'], port_open=snapshot['port_open'],
            original_running=snapshot['original_running'],
            inspection_errors=snapshot.get('inspection_errors', []), clean=clean))
        if stable >= stable_samples or clock()-start >= timeout:
            return dict(snapshot, passed=stable >= stable_samples,
                        stable_samples=stable, history=history)
        pause(interval)
