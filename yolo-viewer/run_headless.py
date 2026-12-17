"""Run one PetKit viewer in a headless macOS service context."""
from __future__ import annotations

import argparse
import errno
import fcntl
import os
from pathlib import Path
import plistlib
import pwd
import shlex
import sys

import run_local


DAEMON_LABEL = "com.petkit.viewer.headless"


def loopback_command(known_hosts: Path, state_home: Path, username: str) -> list[str]:
    worker = shlex.join([
        "/usr/bin/env", f"XDG_STATE_HOME={state_home}", sys.executable, "-u",
        str(Path(__file__).resolve()), "--ssh-worker",
    ])
    return [
        "/usr/bin/ssh", "-F", "/dev/null", "-nT", "-l", username,
        "-o", "BatchMode=yes", "-o", "IdentityAgent=none", "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={known_hosts}",
        "-o", "GlobalKnownHostsFile=/dev/null", "-o", "UpdateHostKeys=no",
        "-o", "ClearAllForwardings=yes", "-o", "ForwardAgent=no", "-o", "ConnectTimeout=4",
        "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3", "127.0.0.1", worker,
    ]


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--launchd-plist", action="store_true", help="render a system LaunchDaemon plist and exit")
    cli.add_argument("--ssh-worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if os.getuid() == 0 or os.geteuid() == 0:
        print("Run Petcam as an unprivileged user", file=sys.stderr)
        return 2
    if args.launchd_plist:
        user = pwd.getpwuid(os.getuid())
        plistlib.dump({
            "Label": DAEMON_LABEL,
            "UserName": user.pw_name,
            "ProgramArguments": [sys.executable, str(Path(__file__).resolve())],
            "WorkingDirectory": str(run_local.ROOT),
            "EnvironmentVariables": {"HOME": user.pw_dir},
            "RunAtLoad": True,
            "KeepAlive": True,
            "ThrottleInterval": 30,
            "StandardOutPath": "/dev/null",
            "StandardErrorPath": "/var/log/petcam-headless.log",
        }, sys.stdout.buffer)
        return 0
    os.umask(0o077)
    home = Path.home()
    state_home = Path(os.environ.get("XDG_STATE_HOME") or home / ".local" / "state").resolve()
    state = state_home / "petcam"
    state.mkdir(parents=True, mode=0o700, exist_ok=True)
    pinned = state / "loopback-known-hosts"
    if not args.ssh_worker and pinned.is_file():
        argv = loopback_command(pinned, state_home, pwd.getpwuid(os.getuid()).pw_name)
        os.execv(argv[0], argv)
    fd = os.open(state / "viewer.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            if not args.ssh_worker:
                return 0
            print("Headless SSH worker waiting for viewer lock", file=sys.stderr, flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        lock.truncate()
        lock.write(f"{os.getpid()}\n")
        lock.flush()
        os.chdir(run_local.ROOT)
        os.environ["PATH"] = os.pathsep.join(str(p) for p in (
            home / ".hermes" / "hermes-agent" / ".hermes" / "bin",
            home / ".local" / "bin", "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin",
            os.environ.get("PATH", "/usr/bin:/bin"),
        ))
        os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
        return run_local.main(show_link=False)


if __name__ == "__main__":
    raise SystemExit(main())
