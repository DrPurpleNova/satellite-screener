"""Tests for screener.download (the network is always mocked)."""

import json
import os
import time

import pytest

from screener import download
from screener.download import DownloadError, download_catalog, validate

GOOD = json.dumps([{"OBJECT_NAME": "SAT A", "NORAD_CAT_ID": 900},
                   {"OBJECT_NAME": "SAT B", "NORAD_CAT_ID": 100001}]).encode()


class FakeResponse:
    def __init__(self, content: bytes, status: int = 200):
        self.content = content
        self.status_code = status


@pytest.fixture
def fake_get(monkeypatch):
    """Replace requests.get; record calls; the test sets the response."""
    calls = []
    state = {"response": FakeResponse(GOOD)}

    def get(url, headers=None, timeout=None):
        calls.append({"url": url, "headers": headers, "timeout": timeout})
        return state["response"]

    monkeypatch.setattr(download.requests, "get", get)
    return calls, state


def make_old(path, seconds):
    t = time.time() - seconds
    os.utime(path, (t, t))


def test_downloads_when_missing(tmp_path, fake_get):
    calls, _ = fake_get
    path = tmp_path / "data" / "active.json"
    assert download_catalog(path) is True
    assert path.read_bytes() == GOOD
    assert len(calls) == 1
    assert calls[0]["timeout"] is not None
    assert "satellite-screener" in calls[0]["headers"]["User-Agent"]


def test_fresh_cache_skips_network(tmp_path, fake_get):
    calls, _ = fake_get
    path = tmp_path / "active.json"
    path.write_bytes(b"[]")
    make_old(path, 30 * 60)  # 30 minutes old
    assert download_catalog(path) is False
    assert calls == []
    assert path.read_bytes() == b"[]"


def test_stale_cache_is_replaced(tmp_path, fake_get):
    path = tmp_path / "active.json"
    path.write_bytes(b"[]")
    make_old(path, 3 * 3600)  # 3 hours old
    assert download_catalog(path) is True
    assert path.read_bytes() == GOOD


def test_force_ignores_fresh_cache(tmp_path, fake_get):
    path = tmp_path / "active.json"
    path.write_bytes(b"[]")
    assert download_catalog(path, force=True) is True
    assert path.read_bytes() == GOOD


@pytest.mark.parametrize("body", [
    b"GP data has not updated since your last successful download",
    b"{}",
    b"[]",
    b"[1, 2, 3]",
])
def test_bad_body_keeps_old_file(tmp_path, fake_get, body):
    _, state = fake_get
    state["response"] = FakeResponse(body)
    path = tmp_path / "active.json"
    path.write_bytes(b"OLD")
    make_old(path, 3 * 3600)
    with pytest.raises(DownloadError):
        download_catalog(path)
    assert path.read_bytes() == b"OLD"
    assert [p.name for p in tmp_path.iterdir()] == ["active.json"]  # no temp left


def test_http_error_keeps_old_file(tmp_path, fake_get):
    _, state = fake_get
    state["response"] = FakeResponse(b"Forbidden", status=403)
    path = tmp_path / "active.json"
    path.write_bytes(b"OLD")
    make_old(path, 3 * 3600)
    with pytest.raises(DownloadError, match="HTTP 403: 'Forbidden'"):
        download_catalog(path)
    assert path.read_bytes() == b"OLD"


def test_validate_returns_records():
    assert [r["NORAD_CAT_ID"] for r in validate(GOOD)] == [900, 100001]


def test_main_reports_failure(tmp_path, fake_get, capsys):
    _, state = fake_get
    state["response"] = FakeResponse(b"not json")
    code = download.main(["--path", str(tmp_path / "a.json")])
    assert code == 1
    assert "Download failed" in capsys.readouterr().err
