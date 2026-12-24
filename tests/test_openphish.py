import runpy
import sys
from functools import partial

import pytest
import requests

from src.config import PROJECT_ROOT
from src.data import openphish, phishing_history
from src.data.openphish import extract_domain, fetch_phishing_domains
from src.data.phishing_history import load_history, update_history
from src.features import build_dataset as build_dataset_module

COLLECT_SCRIPT = PROJECT_ROOT / "app" / "_collect_openphish.py"


class FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        pass


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any request that a test does not replace fails, so no test can reach the network."""
    def blocked(*args, **kwargs):
        raise requests.ConnectionError("network is blocked in tests")

    monkeypatch.setattr(requests, "get", blocked)


@pytest.fixture
def serve_feed(monkeypatch):
    def serve(text: str) -> None:
        monkeypatch.setattr(openphish.requests, "get", lambda *args, **kwargs: FakeResponse(text))

    return serve


@pytest.fixture
def history_path(tmp_path):
    return tmp_path / "raw" / "history.csv"


@pytest.fixture
def run_collector(monkeypatch, history_path):
    """Runs the collector script against a temporary history file."""
    monkeypatch.setattr(phishing_history, "update_history", partial(update_history, path=history_path))
    monkeypatch.setattr(sys, "path", list(sys.path))
    return lambda: runpy.run_path(str(COLLECT_SCRIPT), run_name="__main__")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://login.example.com/path?q=1", "login.example.com"),
        ("https://WWW.Example.COM:8080/", "example.com"),
        ("http://user:secret@example.com/", "example.com"),
        ("http://[::1", None),  # urlparse raises ValueError
        ("http://a.b/", None),  # too short for a valid domain
        ("not a url", None),
        ("", None),
    ],
)
def test_extract_domain(url, expected):
    assert extract_domain(url) == expected


def test_fetch_phishing_domains_skips_blank_and_invalid_lines(serve_feed):
    serve_feed("https://a.example.com/1\n\nhttps://a.example.com/2\nhttp://[::1\nhttps://b.example.com/\n")
    assert fetch_phishing_domains() == {"a.example.com", "b.example.com"}


def test_history_keeps_every_url_including_rejected(history_path):
    urls = ['https://a.example.com/?q=1,"x"', "https://a.example.com/2", "http://[::1"]
    stats = update_history(urls, history_path)

    assert stats == (3, 3, 1, 3)
    rows = load_history(history_path)
    assert [row["url"] for row in rows] == urls
    assert [row["domain"] for row in rows] == ["a.example.com", "a.example.com", ""]
    assert {row["source"] for row in rows} == {"openphish"}


def test_history_adds_only_new_urls_and_keeps_first_seen(history_path):
    history_path.parent.mkdir(parents=True)
    old_row = "https://a.example.com/,a.example.com,2020-01-01,openphish"
    history_path.write_text(f"url,domain,first_seen,source\n{old_row}\n", encoding="utf-8")

    stats = update_history(
        ["https://a.example.com/", "https://b.example.com/", "https://b.example.com/"], history_path
    )

    assert (stats.new, stats.total) == (1, 2)
    rows = load_history(history_path)
    assert rows[0]["first_seen"] == "2020-01-01"
    assert rows[1]["url"] == "https://b.example.com/"


def test_empty_feed_raises_and_keeps_history(history_path):
    update_history(["https://a.example.com/"], history_path)
    before = history_path.read_bytes()

    with pytest.raises(ValueError, match="empty"):
        update_history([], history_path)
    assert history_path.read_bytes() == before


def test_unexpected_columns_raise_and_keep_file(history_path):
    history_path.parent.mkdir(parents=True)
    history_path.write_text("domain\nexample.com\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unexpected columns"):
        update_history(["https://a.example.com/"], history_path)
    assert history_path.read_text(encoding="utf-8") == "domain\nexample.com\n"


def test_collector_saves_feed(serve_feed, run_collector, history_path):
    serve_feed("https://a.example.com/\nhttps://b.example.com/\n")
    run_collector()
    assert len(load_history(history_path)) == 2


def test_collector_exits_with_1_and_keeps_history_when_download_fails(run_collector, history_path, caplog):
    update_history(["https://a.example.com/"], history_path)
    before = history_path.read_bytes()

    with pytest.raises(SystemExit) as exc_info:
        run_collector()

    assert exc_info.value.code == 1
    assert "network is blocked in tests" in caplog.text
    assert history_path.read_bytes() == before


def test_build_dataset_works_with_openphish_feed(serve_feed, monkeypatch):
    serve_feed("https://login.example.com/a\nhttps://login.example.com/b\nhttp://[::1\n")
    monkeypatch.setattr(build_dataset_module, "load_tranco_domains", lambda: {"example.org", "example.net"})

    df = build_dataset_module.build_dataset()

    assert dict(zip(df["domain"], df["label"], strict=True)) == {
        "login.example.com": "phishing",
        "example.org": "legit",
        "example.net": "legit",
    }
    assert not df.isna().any().any()
