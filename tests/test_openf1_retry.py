import pandas as pd

from rcl import ingest


class _Resp:
    def __init__(self, status, payload=None, headers=None):
        self.status_code = status
        self._payload = payload or []
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_retries_after_429(monkeypatch):
    replies = iter([_Resp(429, headers={"Retry-After": "0"}),
                    _Resp(429, headers={"Retry-After": "0"}),
                    _Resp(200, payload=[{"driver_number": 1}])])
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: next(replies))
    monkeypatch.setattr(ingest, "MIN_REQUEST_SPACING_S", 0.0)
    out = ingest.openf1_get("drivers", session_key=1)
    assert isinstance(out, pd.DataFrame) and len(out) == 1


def test_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: _Resp(429, headers={"Retry-After": "0"}))
    monkeypatch.setattr(ingest, "MIN_REQUEST_SPACING_S", 0.0)
    try:
        ingest.openf1_get("drivers", session_key=1)
    except RuntimeError as e:
        assert "429" in str(e)
    else:
        raise AssertionError("expected failure after retries")


def test_no_results_404_is_empty(monkeypatch):
    monkeypatch.setattr(ingest.requests, "get",
                        lambda *a, **k: _Resp(404, payload={"detail": "No results found."}))
    monkeypatch.setattr(ingest, "MIN_REQUEST_SPACING_S", 0.0)
    assert ingest.openf1_get("team_radio", session_key=1).empty


def test_other_404_still_raises(monkeypatch):
    monkeypatch.setattr(ingest.requests, "get",
                        lambda *a, **k: _Resp(404, payload={"detail": "Not Found"}))
    monkeypatch.setattr(ingest, "MIN_REQUEST_SPACING_S", 0.0)
    try:
        ingest.openf1_get("team_rdio", session_key=1)
    except RuntimeError as e:
        assert "404" in str(e)
    else:
        raise AssertionError("expected an unrelated 404 to raise")
