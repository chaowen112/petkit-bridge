import pytest
from urllib.parse import unquote, urlsplit

from run_local import find_petkit_stream, make_rtsp_url, validate_url


def test_api_and_rtsp_urls_reject_embedded_credentials():
    assert validate_url("http://relay.example:1984/", "http", "GO2RTC_API_URL") == "http://relay.example:1984"
    assert validate_url("rtsp://relay.example:8554/", "rtsp", "GO2RTC_RTSP_BASE_URL") == "rtsp://relay.example:8554"
    with pytest.raises(RuntimeError):
        validate_url("http://user:password@relay.example:1984", "http", "GO2RTC_API_URL")
    with pytest.raises(RuntimeError):
        validate_url("http://relay.example:8554", "rtsp", "GO2RTC_RTSP_BASE_URL")


def test_find_petkit_stream_selects_one_or_explicit_choice():
    streams = {"petkit_device-1": {}, "other": {}}
    assert find_petkit_stream(streams) == "petkit_device-1"
    assert find_petkit_stream(streams, "petkit_device-1") == "petkit_device-1"


def test_find_petkit_stream_requires_selection_when_ambiguous():
    with pytest.raises(RuntimeError, match="found 0"):
        find_petkit_stream({"other": {}})
    with pytest.raises(RuntimeError, match="found 2"):
        find_petkit_stream({"petkit_one": {}, "petkit_two": {}})


def test_rtsp_url_uses_basic_auth_and_encodes_credentials():
    result = make_rtsp_url("rtsp://relay.example:8554", "viewer", "fake:password", "petkit_device-1")
    parts = urlsplit(result)
    assert parts.hostname == "relay.example"
    assert parts.port == 8554
    assert parts.username == "viewer"
    assert parts.password is not None
    assert unquote(parts.password) == "fake:password"
    assert parts.path == "/petkit_device-1"


def test_telegram_alert_target_requires_a_numeric_telegram_chat():
    from run_local import validate_telegram_target

    assert validate_telegram_target("telegram:-100123:4478") == "telegram:-100123:4478"
    assert validate_telegram_target("") == ""
    with pytest.raises(RuntimeError, match="Telegram target"):
        validate_telegram_target("https://example.com/")


def test_noninteractive_start_never_prints_the_bearer_link(monkeypatch, capsys):
    import sys
    from types import SimpleNamespace
    import run_local

    token = "test-secret-viewer-token"
    env = {
        "GO2RTC_API_URL": "http://relay.example:1984",
        "GO2RTC_RTSP_BASE_URL": "rtsp://relay.example:8554",
        "GO2RTC_API_USERNAME": "user",
        "GO2RTC_API_PASSWORD": "pass",
        "YOLO_VIEWER_TOKEN": token,
    }
    for key in ("YOLO_VIEWER_TOKEN", "YOLO_RTSP_URL", "YOLO_MODEL", "YOLO_INFERENCE_FPS",
                "YOLO_CAT_ALERT_TARGET", "YOLO_CAT_ALERT_MIN_CONFIDENCE",
                "YOLO_CAT_ALERT_COOLDOWN_SECONDS", "OPENCV_LOG_LEVEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(run_local, "load_local_env", lambda: env)
    monkeypatch.setattr(run_local, "api_get", lambda *args: {})
    monkeypatch.setattr(run_local, "wait_for_petkit_stream", lambda *args: "petkit_test")
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *args, **kwargs: None))
    assert run_local.main(show_link=False) == 0
    assert token not in capsys.readouterr().out
