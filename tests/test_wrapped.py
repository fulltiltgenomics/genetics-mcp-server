"""The per-user year-in-review: storage, the front-page endpoint and the loader script."""

import io
import json

import pytest
from conftest import authed_client, temp_singleton_db

from genetics_mcp_server.db.chat_history_db import ChatHistoryDB
from genetics_mcp_server.scripts import wrapped as script

CONTENT = {
    "title": "Your 2026",
    "intro": "hello",
    "stats": [{"value": "12", "label": "questions"}],
    "cards": [{"title": "Reminder", "body": "**bold**", "printable": True}],
    "match": {"name": "Someone", "body": "you both asked about PCSK9"},
}


@pytest.fixture
def test_db():
    with temp_singleton_db(ChatHistoryDB) as db:
        yield db


@pytest.fixture
def client(test_db):
    with authed_client(
        "genetics_mcp_server.routers.wrapped.get_chat_history_db", test_db, user="a@example.org"
    ) as client:
        yield client


def test_a_user_without_a_row_gets_null(client, test_db):
    test_db.set_wrapped("b@example.org", 2026, CONTENT)
    response = client.get("/chat/v1/chat/wrapped")
    assert response.status_code == 200
    assert response.json() is None


def test_the_latest_year_is_served(client, test_db):
    test_db.set_wrapped("a@example.org", 2025, {"title": "old"})
    test_db.set_wrapped("a@example.org", 2026, CONTENT)
    body = client.get("/chat/v1/chat/wrapped").json()
    assert body["year"] == 2026
    assert body["content"] == CONTENT


def test_set_replaces_and_delete_removes(test_db):
    test_db.set_wrapped("a@example.org", 2026, {"title": "first"})
    test_db.set_wrapped("a@example.org", 2026, CONTENT)
    assert test_db.get_wrapped("a@example.org") == (2026, CONTENT)
    assert [row[:2] for row in test_db.list_wrapped()] == [("a@example.org", 2026)]
    assert test_db.delete_wrapped("a@example.org", 2026)
    assert not test_db.delete_wrapped("a@example.org", 2026)
    assert test_db.get_wrapped("a@example.org") is None


def test_script_validates_before_storing(test_db, monkeypatch):
    monkeypatch.setattr(script, "get_chat_history_db", lambda: test_db)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"cards": []})))
    with pytest.raises(ValueError):
        script.main(["set", "a@example.org", "2026"])
    assert test_db.get_wrapped("a@example.org") is None

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(CONTENT)))
    assert script.main(["set", "a@example.org", "2026"]) == 0
    assert test_db.get_wrapped("a@example.org") == (2026, CONTENT)
    assert script.main(["delete", "a@example.org", "2026"]) == 0
    assert script.main(["delete", "a@example.org", "2026"]) == 1
