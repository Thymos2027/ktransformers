"""Non-interactive SSH must never inherit the detached launcher's standard input."""
import subprocess


def ssh(alias, command, timeout=20):
    args = ['ssh','-n','-T','-o','BatchMode=yes','-o','ConnectTimeout=8',
            '-o','ConnectionAttempts=1','-o','ServerAliveInterval=5',
            '-o','ServerAliveCountMax=1',alias,command]
    result = subprocess.run(args,stdin=subprocess.DEVNULL,capture_output=True,
        text=True,encoding='utf-8',errors='replace',timeout=timeout,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:
        raise RuntimeError(f'{alias} exit {result.returncode}: {(result.stderr or result.stdout)[-800:]}')
    return result.stdout
