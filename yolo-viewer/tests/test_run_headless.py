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
