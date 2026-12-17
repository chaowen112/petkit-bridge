import fcntl
import os
from pathlib import Path
import subprocess
import sys


RUNNER = Path(__file__).resolve().parents[1] / "run_headless.py"


def test_second_scheduler_tick_exits_without_starting_another_viewer(tmp_path):
    state = tmp_path / "petcam"
    state.mkdir(mode=0o700)
    with (state / "viewer.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = {**os.environ, "XDG_STATE_HOME": str(tmp_path)}
        result = subprocess.run([sys.executable, str(RUNNER)], env=env, capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr.decode()


def test_daemon_config_keeps_viewer_unprivileged_and_independent_of_login(tmp_path):
    import plistlib
    import pwd

    state = tmp_path / "petcam"
    state.mkdir(mode=0o700)
    command = [sys.executable, str(RUNNER), "--launchd-plist"]
    env = {**os.environ, "XDG_STATE_HOME": str(tmp_path)}
    with (state / "viewer.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run(command, check=True, capture_output=True, cwd=tmp_path, env=env, timeout=5)
    config = plistlib.loads(result.stdout)
    assert config["UserName"] == pwd.getpwuid(os.getuid()).pw_name
    assert config["UserName"] != "root"
    assert config["RunAtLoad"] and config["KeepAlive"]
    assert config["WorkingDirectory"] == str(RUNNER.parent)
    assert config["ProgramArguments"][-1] == str(RUNNER)
    assert "AssociatedBundleIdentifiers" not in config
    assert not config.get("LimitLoadToSessionType")


def test_loopback_command_pins_host_and_reenters_only_as_worker(tmp_path):
    import shlex
    import run_headless

    pinned = tmp_path / "known_hosts"
    argv = run_headless.loopback_command(pinned, tmp_path, "viewer")
    assert argv[0] == "/usr/bin/ssh"
    assert "StrictHostKeyChecking=yes" in argv
    assert f"UserKnownHostsFile={pinned}" in argv
    assert "IdentityAgent=none" in argv
    assert "ClearAllForwardings=yes" in argv
    assert argv[-2] == "127.0.0.1"
    remote = shlex.split(argv[-1])
    assert remote[:2] == ["/usr/bin/env", f"XDG_STATE_HOME={tmp_path}"]
    assert remote[-2:] == [str(RUNNER), "--ssh-worker"]


def test_supervised_worker_waits_for_live_viewer_instead_of_racing_it(tmp_path):
    from select import select

    state = tmp_path / "petcam"
    state.mkdir(mode=0o700)
    (state / "loopback-known-hosts").touch()
    with (state / "viewer.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = {**os.environ, "XDG_STATE_HOME": str(tmp_path)}
        with subprocess.Popen([sys.executable, str(RUNNER), "--ssh-worker"], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as worker:
            try:
                assert worker.stderr is not None
                assert select([worker.stderr], [], [], 5)[0], "worker did not report lock wait"
                line = worker.stderr.readline()
                assert b"waiting for viewer lock" in line
                assert worker.poll() is None
            finally:
                worker.terminate()
                worker.communicate(timeout=5)
