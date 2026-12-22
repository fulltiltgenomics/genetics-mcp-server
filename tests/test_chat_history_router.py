"""Integration tests for chat history router endpoints."""

from unittest.mock import MagicMock, patch

import pytest
from conftest import authed_client, temp_singleton_db
from fastapi.testclient import TestClient
from helpers import seed_session

from genetics_mcp_server.auth import auth_required
from genetics_mcp_server.chat_api import app
from genetics_mcp_server.db.chat_history_db import ChatHistoryDB


@pytest.fixture
def test_db():
    """Create a temporary database for testing."""
    with temp_singleton_db(ChatHistoryDB) as db:
        yield db


@pytest.fixture
def client_with_auth(test_db):
    """Create a test client with mocked authentication and database."""
    with authed_client(
        "genetics_mcp_server.routers.chat_history.get_chat_history_db", test_db
    ) as client:
        yield client


class TestSessionEndpoints:
    """Tests for chat session endpoints."""

    def test_create_session(self, client_with_auth):
        """Test creating a new chat session."""
        response = client_with_auth.post(
            "/chat/v1/chat/sessions",
            json={},
        )

        assert response.status_code == 200
        data = response.json()
        assert "id" in data
        assert "created_at" in data

    def test_create_session_with_phenotype(self, client_with_auth):
        """Test creating a session with phenotype code."""
        response = client_with_auth.post(
            "/chat/v1/chat/sessions",
            json={"phenotype_code": "T2D"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "id" in data

    def test_list_sessions_empty(self, client_with_auth):
        """Test listing sessions when none exist."""
        response = client_with_auth.get("/chat/v1/chat/sessions")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 0

    def test_list_sessions(self, client_with_auth):
        """Test listing sessions after creating some."""
        # create sessions
        client_with_auth.post("/chat/v1/chat/sessions", json={})
        client_with_auth.post("/chat/v1/chat/sessions", json={})

        response = client_with_auth.get("/chat/v1/chat/sessions")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2

    def test_list_sessions_with_limit(self, client_with_auth):
        """Test limiting session list results."""
        for _ in range(5):
            client_with_auth.post("/chat/v1/chat/sessions", json={})

        response = client_with_auth.get("/chat/v1/chat/sessions?limit=3")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 3

    def test_get_session(self, client_with_auth):
        """Test getting a specific session."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        response = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == session_id
        assert "messages" in data

    def test_get_session_not_found(self, client_with_auth):
        """Test getting a non-existent session."""
        response = client_with_auth.get("/chat/v1/chat/sessions/nonexistent-id")

        assert response.status_code == 404

    def test_update_session_title(self, client_with_auth):
        """Test updating session title."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        response = client_with_auth.put(
            f"/chat/v1/chat/sessions/{session_id}",
            json={"title": "Test Chat Title"},
        )

        assert response.status_code == 200
        assert response.json()["updated"] is True

        # verify the title was set
        get_resp = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}")
        assert get_resp.json()["title"] == "Test Chat Title"

    def test_update_session_title_is_trimmed(self, client_with_auth):
        session_id = client_with_auth.post("/chat/v1/chat/sessions", json={}).json()["id"]

        response = client_with_auth.put(
            f"/chat/v1/chat/sessions/{session_id}", json={"title": "  APOE notes \n"}
        )

        assert response.status_code == 200
        get_resp = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}")
        assert get_resp.json()["title"] == "APOE notes"

    @pytest.mark.parametrize("title", ["", "   ", "x" * 201])
    def test_update_session_rejects_unusable_title(self, client_with_auth, title):
        session_id = client_with_auth.post("/chat/v1/chat/sessions", json={}).json()["id"]
        client_with_auth.put(f"/chat/v1/chat/sessions/{session_id}", json={"title": "Kept"})

        response = client_with_auth.put(
            f"/chat/v1/chat/sessions/{session_id}", json={"title": title}
        )

        assert response.status_code == 422
        get_resp = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}")
        assert get_resp.json()["title"] == "Kept"

    def test_update_session_rating(self, client_with_auth):
        """Test updating session rating."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        response = client_with_auth.put(
            f"/chat/v1/chat/sessions/{session_id}",
            json={"rating": 5},
        )

        assert response.status_code == 200

    def test_update_session_not_found(self, client_with_auth):
        """Test updating a non-existent session."""
        response = client_with_auth.put(
            "/chat/v1/chat/sessions/nonexistent-id",
            json={"title": "Test"},
        )

        assert response.status_code == 404

    def test_delete_session(self, client_with_auth):
        """Test deleting a session."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        response = client_with_auth.delete(f"/chat/v1/chat/sessions/{session_id}")

        assert response.status_code == 200
        assert response.json()["deleted"] is True

        # verify the session is gone
        get_resp = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}")
        assert get_resp.status_code == 404

    def test_delete_session_not_found(self, client_with_auth):
        """Test deleting a non-existent session."""
        response = client_with_auth.delete("/chat/v1/chat/sessions/nonexistent-id")

        assert response.status_code == 404


class TestMessageEndpoints:
    """Tests for chat message endpoints."""

    def test_save_message(self, client_with_auth):
        """Test saving a message to a session."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        response = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={
                "id": "msg-1",
                "role": "user",
                "content": "Hello, world!",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "msg-1"
        assert data["role"] == "user"
        assert data["content"] == "Hello, world!"

    def test_save_message_with_content_json(self, client_with_auth):
        """Test saving a message with JSON content blocks."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        content_json = '[{"type": "text", "text": "Hello"}]'
        response = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={
                "id": "msg-1",
                "role": "assistant",
                "content": "Hello",
                "content_json": content_json,
            },
        )

        assert response.status_code == 200
        assert response.json()["content_json"] == content_json

    def test_save_message_with_tool_results_json(self, client_with_auth):
        """Test that tool_results_json round-trips through save and get."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        content_json = '[{"type": "tool_use", "id": "tu_1", "name": "x", "input": {}}]'
        tool_results_json = (
            '[{"type": "tool_result", "tool_use_id": "tu_1", "content": "{\\"rows\\": 5}"}]'
        )
        response = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={
                "id": "msg-1",
                "role": "assistant",
                "content": "Done",
                "content_json": content_json,
                "tool_results_json": tool_results_json,
            },
        )

        assert response.status_code == 200
        assert response.json()["tool_results_json"] == tool_results_json

        # round-trips through GET session detail
        detail = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}")
        assert detail.status_code == 200
        msg = detail.json()["messages"][0]
        assert msg["tool_results_json"] == tool_results_json

    def test_save_message_invalid_role(self, client_with_auth):
        """Test that invalid role is rejected."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        response = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={
                "id": "msg-1",
                "role": "system",
                "content": "Hello",
            },
        )

        assert response.status_code == 400

    def test_save_message_session_not_found(self, client_with_auth):
        """Test saving message to non-existent session."""
        response = client_with_auth.post(
            "/chat/v1/chat/sessions/nonexistent-id/messages",
            json={
                "id": "msg-1",
                "role": "user",
                "content": "Hello",
            },
        )

        assert response.status_code == 404

    def test_get_session_messages(self, client_with_auth):
        """Test retrieving messages from a session."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        # add messages
        client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={"id": "msg-1", "role": "user", "content": "Hello"},
        )
        client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={"id": "msg-2", "role": "assistant", "content": "Hi there!"},
        )

        response = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}")

        assert response.status_code == 200
        messages = response.json()["messages"]
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

    def test_rate_message_thumbs_up(self, client_with_auth):
        """Test rating a message with thumbs up."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={"id": "msg-1", "role": "assistant", "content": "Response"},
        )

        response = client_with_auth.put(
            "/chat/v1/chat/messages/msg-1/rating",
            json={"thumbs_up": True},
        )

        assert response.status_code == 200
        assert response.json()["updated"] is True

    def test_rate_message_thumbs_down(self, client_with_auth):
        """Test rating a message with thumbs down."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={"id": "msg-1", "role": "assistant", "content": "Response"},
        )

        response = client_with_auth.put(
            "/chat/v1/chat/messages/msg-1/rating",
            json={"thumbs_up": False},
        )

        assert response.status_code == 200

    def test_rate_message_clear(self, client_with_auth):
        """Test clearing a message rating."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={"id": "msg-1", "role": "assistant", "content": "Response"},
        )

        response = client_with_auth.put(
            "/chat/v1/chat/messages/msg-1/rating",
            json={"thumbs_up": None},
        )

        assert response.status_code == 200

    def test_rate_message_not_found(self, client_with_auth):
        """Test rating a non-existent message."""
        response = client_with_auth.put(
            "/chat/v1/chat/messages/nonexistent/rating",
            json={"thumbs_up": True},
        )

        assert response.status_code == 404


class TestSessionPreview:
    """Tests for session preview functionality."""

    def test_session_preview_from_first_message(self, client_with_auth):
        """Test that session preview is generated from first user message."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        # add a user message
        client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={"id": "msg-1", "role": "user", "content": "What is APOE?"},
        )

        # list sessions to get preview
        response = client_with_auth.get("/chat/v1/chat/sessions")

        assert response.status_code == 200
        sessions = response.json()
        assert len(sessions) == 1
        assert sessions[0]["preview"] == "What is APOE?"

    def test_session_title_overrides_preview(self, client_with_auth):
        """Test that explicit title overrides preview."""
        create_resp = client_with_auth.post("/chat/v1/chat/sessions", json={})
        session_id = create_resp.json()["id"]

        # add message and set title
        client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={"id": "msg-1", "role": "user", "content": "What is APOE?"},
        )
        client_with_auth.put(
            f"/chat/v1/chat/sessions/{session_id}",
            json={"title": "APOE Discussion"},
        )

        # list sessions
        response = client_with_auth.get("/chat/v1/chat/sessions")

        assert response.status_code == 200
        sessions = response.json()
        assert sessions[0]["title"] == "APOE Discussion"
        assert sessions[0]["preview"] is None


class TestShareAndForkEndpoints:
    """Tests for session sharing and forking endpoints."""

    @pytest.fixture
    def two_user_clients(self, test_db):
        """Create two test clients with different authenticated users."""

        # owner client
        async def mock_auth_owner():
            return "owner@example.com"

        app.dependency_overrides[auth_required] = mock_auth_owner

        with patch(
            "genetics_mcp_server.routers.chat_history.get_chat_history_db", return_value=test_db
        ):
            with TestClient(app) as owner_client:
                # create a session with a message as owner
                create_resp = owner_client.post("/chat/v1/chat/sessions", json={})
                session_id = create_resp.json()["id"]
                owner_client.post(
                    f"/chat/v1/chat/sessions/{session_id}/messages",
                    json={"id": "msg-1", "role": "user", "content": "Hello from owner"},
                )

        app.dependency_overrides.clear()

        yield test_db, session_id

    def _make_client(self, test_db, user_email):
        """Helper to create a test client for a specific user."""

        async def mock_auth():
            return user_email

        app.dependency_overrides[auth_required] = mock_auth

        return patch(
            "genetics_mcp_server.routers.chat_history.get_chat_history_db", return_value=test_db
        )

    def test_owner_can_share_session(self, two_user_clients):
        """Test that the session owner can share a session."""
        test_db, session_id = two_user_clients

        with self._make_client(test_db, "owner@example.com"):
            with TestClient(app) as client:
                response = client.put(
                    f"/chat/v1/chat/sessions/{session_id}/share",
                    json={"shared": True},
                )

        app.dependency_overrides.clear()

        assert response.status_code == 200
        assert response.json()["shared"] is True

    def test_non_owner_cannot_share_session(self, two_user_clients):
        """Test that a non-owner gets 403 when trying to share."""
        test_db, session_id = two_user_clients

        with self._make_client(test_db, "other@example.com"):
            with TestClient(app) as client:
                response = client.put(
                    f"/chat/v1/chat/sessions/{session_id}/share",
                    json={"shared": True},
                )

        app.dependency_overrides.clear()

        assert response.status_code == 403

    def test_non_owner_can_access_shared_session(self, two_user_clients):
        """Test that a non-owner can access a shared session via GET."""
        test_db, session_id = two_user_clients

        # owner shares the session
        with self._make_client(test_db, "owner@example.com"):
            with TestClient(app) as client:
                client.put(
                    f"/chat/v1/chat/sessions/{session_id}/share",
                    json={"shared": True},
                )
        app.dependency_overrides.clear()

        # non-owner accesses the shared session
        with self._make_client(test_db, "other@example.com"):
            with TestClient(app) as client:
                response = client.get(f"/chat/v1/chat/sessions/{session_id}")
        app.dependency_overrides.clear()

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == session_id
        assert data["is_owner"] is False
        assert len(data["messages"]) == 1

    def test_non_owner_cannot_access_non_shared_session(self, two_user_clients):
        """Test that a non-owner gets 404 for a non-shared session."""
        test_db, session_id = two_user_clients

        with self._make_client(test_db, "other@example.com"):
            with TestClient(app) as client:
                response = client.get(f"/chat/v1/chat/sessions/{session_id}")
        app.dependency_overrides.clear()

        assert response.status_code == 404

    def test_fork_shared_session(self, two_user_clients):
        """Test that an authenticated user can fork a shared session."""
        test_db, session_id = two_user_clients

        # owner shares the session
        with self._make_client(test_db, "owner@example.com"):
            with TestClient(app) as client:
                client.put(
                    f"/chat/v1/chat/sessions/{session_id}/share",
                    json={"shared": True},
                )
        app.dependency_overrides.clear()

        # other user forks the session
        with self._make_client(test_db, "other@example.com"):
            with TestClient(app) as client:
                response = client.post(f"/chat/v1/chat/sessions/{session_id}/fork")
        app.dependency_overrides.clear()

        assert response.status_code == 200
        data = response.json()
        assert "id" in data
        assert data["id"] != session_id

        # verify the forked session has copied messages
        with self._make_client(test_db, "other@example.com"):
            with TestClient(app) as client:
                get_resp = client.get(f"/chat/v1/chat/sessions/{data['id']}")
        app.dependency_overrides.clear()

        assert get_resp.status_code == 200
        forked = get_resp.json()
        assert forked["is_owner"] is True
        assert len(forked["messages"]) == 1
        assert forked["messages"][0]["content"] == "Hello from owner"

    def test_fork_of_a_filed_session_lands_unfiled(self, two_user_clients):
        """The DB layer drops project_id on fork; the router must return that null
        rather than repopulating it from the source session."""
        test_db, session_id = two_user_clients

        with self._make_client(test_db, "owner@example.com"):
            with TestClient(app) as client:
                project_id = client.post("/chat/v1/projects", json={"name": "IBD"}).json()["id"]
                client.put(
                    f"/chat/v1/chat/sessions/{session_id}/project",
                    json={"project_id": project_id},
                )
                client.put(
                    f"/chat/v1/chat/sessions/{session_id}/share",
                    json={"shared": True},
                )
        app.dependency_overrides.clear()

        with self._make_client(test_db, "other@example.com"):
            with TestClient(app) as client:
                response = client.post(f"/chat/v1/chat/sessions/{session_id}/fork")
        app.dependency_overrides.clear()

        assert response.status_code == 200
        assert response.json()["project_id"] is None

    def test_fork_non_shared_session_fails(self, two_user_clients):
        """Test that forking a non-shared session returns 404."""
        test_db, session_id = two_user_clients

        with self._make_client(test_db, "other@example.com"):
            with TestClient(app) as client:
                response = client.post(f"/chat/v1/chat/sessions/{session_id}/fork")
        app.dependency_overrides.clear()

        assert response.status_code == 404

    def test_unshare_blocks_non_owner_access(self, two_user_clients):
        """Test that after unsharing, non-owner gets 404."""
        test_db, session_id = two_user_clients

        # owner shares the session
        with self._make_client(test_db, "owner@example.com"):
            with TestClient(app) as client:
                client.put(
                    f"/chat/v1/chat/sessions/{session_id}/share",
                    json={"shared": True},
                )
        app.dependency_overrides.clear()

        # verify non-owner can access
        with self._make_client(test_db, "other@example.com"):
            with TestClient(app) as client:
                response = client.get(f"/chat/v1/chat/sessions/{session_id}")
        app.dependency_overrides.clear()
        assert response.status_code == 200

        # owner unshares the session
        with self._make_client(test_db, "owner@example.com"):
            with TestClient(app) as client:
                client.put(
                    f"/chat/v1/chat/sessions/{session_id}/share",
                    json={"shared": False},
                )
        app.dependency_overrides.clear()

        # non-owner can no longer access
        with self._make_client(test_db, "other@example.com"):
            with TestClient(app) as client:
                response = client.get(f"/chat/v1/chat/sessions/{session_id}")
        app.dependency_overrides.clear()

        assert response.status_code == 404


def _make_xlsx(sheets: dict[str, list[list]]) -> bytes:
    """Build an in-memory .xlsx from {sheet_name: rows} for tests."""
    import io

    import xlsxwriter

    buf = io.BytesIO()
    wb = xlsxwriter.Workbook(buf, {"in_memory": True})
    for name, rows in sheets.items():
        ws = wb.add_worksheet(name)
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                ws.write(r, c, val)
    wb.close()
    return buf.getvalue()


_XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


class TestAttachmentEndpoints:
    """Tests for file attachment upload/download, focused on Excel parsing."""

    @pytest.fixture
    def tmp_storage(self, tmp_path, monkeypatch):
        # redirect attachment storage to a temp dir for the duration of a test
        from genetics_mcp_server.config import get_settings

        settings = get_settings()
        monkeypatch.setattr(settings, "attachment_storage_path", str(tmp_path))
        return tmp_path

    def _create_session(self, client) -> str:
        return client.post("/chat/v1/chat/sessions", json={}).json()["id"]

    def test_excel_upload_parses_to_tsv(self, client_with_auth, tmp_storage):
        session_id = self._create_session(client_with_auth)
        xlsx = _make_xlsx({"results": [["gene", "trait"], ["BRCA1", "cancer"], ["TP53", "cancer"]]})

        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/attachments",
            files={"file": ("data.xlsx", xlsx, _XLSX_MIME)},
        )
        assert resp.status_code == 200
        att = resp.json()
        assert att["type"] == "excel"

        # raw download still returns the original spreadsheet bytes
        raw = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}/attachments/{att['id']}")
        assert raw.status_code == 200
        assert raw.content == xlsx

        # ?as=text returns the model-ready parsed TSV
        text = client_with_auth.get(
            f"/chat/v1/chat/sessions/{session_id}/attachments/{att['id']}?as=text"
        )
        assert text.status_code == 200
        assert "gene\ttrait" in text.text
        assert "BRCA1\tcancer" in text.text

    def test_multi_sheet_excel_includes_sheet_headers(self, client_with_auth, tmp_storage):
        session_id = self._create_session(client_with_auth)
        xlsx = _make_xlsx(
            {
                "genes": [["gene"], ["BRCA1"]],
                "variants": [["rsid"], ["rs123"]],
            }
        )
        att = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/attachments",
            files={"file": ("multi.xlsx", xlsx, _XLSX_MIME)},
        ).json()

        text = client_with_auth.get(
            f"/chat/v1/chat/sessions/{session_id}/attachments/{att['id']}?as=text"
        ).text
        assert "# Sheet: genes" in text
        assert "# Sheet: variants" in text

    def test_invalid_excel_rejected_and_nothing_stored(self, client_with_auth, tmp_storage):
        session_id = self._create_session(client_with_auth)
        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/attachments",
            files={"file": ("bad.xlsx", b"this is not a spreadsheet", _XLSX_MIME)},
        )
        assert resp.status_code == 400
        # the bad upload left no files behind
        assert (
            not any((tmp_storage / session_id).glob("*"))
            if (tmp_storage / session_id).exists()
            else True
        )

    def test_txt_upload_is_a_data_file(self, client_with_auth, tmp_storage):
        # a plain-text table from a cluster or a text editor is a .txt as often as a .tsv, and
        # browsers send it with an empty or octet-stream MIME type, so the extension has to carry it
        session_id = self._create_session(client_with_auth)
        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/attachments",
            files={"file": ("table.txt", b"a\tb\n1\t2\n", "application/octet-stream")},
        )
        assert resp.status_code == 200
        assert resp.json()["type"] == "tsv"

    def test_rtf_rejected_with_the_fix_and_nothing_stored(self, client_with_auth, tmp_storage):
        session_id = self._create_session(client_with_auth)
        rtf = b"{\\rtf1\\ansi\\ansicpg1252\\cocoartf2822\n{\\fonttbl\\f0\\fnil Menlo;}\nRSID\\tab CHR\\\n}"
        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/attachments",
            files={"file": ("cloz2_triage.tsv", rtf, "text/tab-separated-values")},
        )
        assert resp.status_code == 400
        assert "Make Plain Text" in resp.json()["detail"]
        assert not (tmp_storage / session_id).exists() or not any(
            (tmp_storage / session_id).glob("*")
        )

    def test_tsv_as_text_returns_original(self, client_with_auth, tmp_storage):
        session_id = self._create_session(client_with_auth)
        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/attachments",
            files={"file": ("data.tsv", b"a\tb\n1\t2\n", "text/tab-separated-values")},
        )
        att = resp.json()
        assert att["type"] == "tsv"
        text = client_with_auth.get(
            f"/chat/v1/chat/sessions/{session_id}/attachments/{att['id']}?as=text"
        )
        assert text.status_code == 200
        assert text.text == "a\tb\n1\t2\n"

    def test_data_file_over_the_sandbox_input_cap_is_refused(self, client_with_auth, tmp_storage):
        from genetics_mcp_server.sandbox_client import MAX_INPUT_BYTES

        session_id = self._create_session(client_with_auth)
        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/attachments",
            files={
                "file": ("sumstats.tsv", b"x" * (MAX_INPUT_BYTES + 1), "text/tab-separated-values")
            },
        )
        assert resp.status_code == 400
        assert "genome-wide-significant rows" in resp.json()["detail"]
        assert not (tmp_storage / session_id).exists() or not any(
            (tmp_storage / session_id).iterdir()
        )

    def test_data_file_at_the_cap_is_accepted(self, client_with_auth, tmp_storage):
        from genetics_mcp_server.sandbox_client import MAX_INPUT_BYTES

        session_id = self._create_session(client_with_auth)
        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/attachments",
            files={"file": ("edge.tsv", b"x" * MAX_INPUT_BYTES, "text/tab-separated-values")},
        )
        assert resp.status_code == 200

    def test_excel_is_measured_on_its_tsv_sidecar(self, client_with_auth, tmp_storage, monkeypatch):
        from genetics_mcp_server.routers import chat_history as chat_history_router
        from genetics_mcp_server.sandbox_client import MAX_INPUT_BYTES

        # a small workbook whose TSV is over the cap is refused: the TSV is what is delivered
        monkeypatch.setattr(
            chat_history_router, "excel_to_tsv", lambda content: "x" * (MAX_INPUT_BYTES + 1)
        )
        session_id = self._create_session(client_with_auth)
        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/attachments",
            files={"file": ("small.xlsx", _make_xlsx({"s": [["a"], [1]]}), _XLSX_MIME)},
        )
        assert resp.status_code == 400
        assert "as TSV" in resp.json()["detail"]

    def test_images_keep_their_own_limit(self, client_with_auth, tmp_storage):
        from genetics_mcp_server.sandbox_client import MAX_INPUT_BYTES

        session_id = self._create_session(client_with_auth)
        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/attachments",
            files={"file": ("big.png", b"\x89PNG" + b"0" * MAX_INPUT_BYTES, "image/png")},
        )
        assert resp.status_code == 200


class TestGenerateTitle:
    """The title call must survive models that emit thinking blocks."""

    @staticmethod
    def _session_with_message(client):
        session_id = client.post("/chat/v1/chat/sessions", json={}).json()["id"]
        client.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={"id": "msg-1", "role": "user", "content": "What does APOE do?"},
        )
        return session_id

    @staticmethod
    def _mock_anthropic(blocks):
        response = MagicMock()
        response.content = blocks
        response.stop_reason = "end_turn"
        client = MagicMock()
        client.messages.create = MagicMock(return_value=response)
        return client

    def test_leading_thinking_block_is_skipped(self, client_with_auth):
        session_id = self._session_with_message(client_with_auth)
        anthropic_client = self._mock_anthropic(
            [
                MagicMock(type="thinking", thinking="pondering..."),
                MagicMock(type="text", text='"APOE Gene Function"'),
            ]
        )

        with patch("anthropic.Anthropic", return_value=anthropic_client):
            resp = client_with_auth.post(f"/chat/v1/chat/sessions/{session_id}/generate-title")

        assert resp.status_code == 200
        assert resp.json()["title"] == "APOE Gene Function"
        # a 3-6 word title needs no reasoning, and thinking would eat max_tokens
        kwargs = anthropic_client.messages.create.call_args.kwargs
        assert kwargs["thinking"] == {"type": "disabled"}

    def test_rename_during_generation_wins(self, client_with_auth, test_db):
        session_id = self._session_with_message(client_with_auth)
        owner = test_db._conn.execute(
            "SELECT user_id FROM chat_sessions WHERE id = ?", (session_id,)
        ).fetchone()[0]
        anthropic_client = self._mock_anthropic([MagicMock(type="text", text="Generated Title")])

        def rename_while_generating(**_kwargs):
            # the test client cannot be re-entered from inside the request it is serving
            assert test_db.update_session(session_id, owner, title="My own name")
            return anthropic_client.messages.create.return_value

        anthropic_client.messages.create.side_effect = rename_while_generating

        with patch("anthropic.Anthropic", return_value=anthropic_client):
            resp = client_with_auth.post(f"/chat/v1/chat/sessions/{session_id}/generate-title")

        assert resp.status_code == 200
        assert resp.json()["title"] == "My own name"
        get_resp = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}")
        assert get_resp.json()["title"] == "My own name"

    def test_text_free_response_falls_back_to_first_message(self, client_with_auth):
        """All budget spent on thinking must not store an empty title."""
        session_id = self._session_with_message(client_with_auth)
        anthropic_client = self._mock_anthropic(
            [
                MagicMock(type="thinking", thinking="pondering..."),
            ]
        )

        with patch("anthropic.Anthropic", return_value=anthropic_client):
            resp = client_with_auth.post(f"/chat/v1/chat/sessions/{session_id}/generate-title")

        assert resp.status_code == 200
        assert resp.json()["title"] == "What does APOE do?"


class TestInstructionSetOnMessages:
    """The instruction set in force is recorded per message and read back per message."""

    def _session(self, client):
        return client.post("/chat/v1/chat/sessions", json={}).json()["id"]

    def test_save_message_round_trips_instruction_set_id(self, client_with_auth):
        session_id = self._session(client_with_auth)

        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={
                "id": "m1",
                "role": "user",
                "content": "hello",
                "instruction_set_id": "set-abc",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["instruction_set_id"] == "set-abc"

        detail = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}")
        assert detail.status_code == 200
        assert detail.json()["messages"][0]["instruction_set_id"] == "set-abc"

    def test_omitted_instruction_set_id_is_null(self, client_with_auth):
        session_id = self._session(client_with_auth)

        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={"id": "m1", "role": "user", "content": "hello"},
        )
        assert resp.status_code == 200
        assert resp.json()["instruction_set_id"] is None

    def test_resave_without_the_field_clears_it(self, client_with_auth):
        """Documents the ON CONFLICT semantics: a re-save is a full replace of the row.

        Same behaviour as tool_profile and literature_backend, so every save path has to
        carry the field, not only the first save of a message.
        """
        session_id = self._session(client_with_auth)
        client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={
                "id": "m1",
                "role": "assistant",
                "content": "draft",
                "instruction_set_id": "set-abc",
            },
        )

        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={"id": "m1", "role": "assistant", "content": "final"},
        )
        assert resp.status_code == 200
        assert resp.json()["instruction_set_id"] is None

        detail = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}")
        assert detail.json()["messages"][0]["instruction_set_id"] is None


class TestVerbosityOnMessages:
    """The answer detail in force is recorded per message, so reopening a conversation can
    restore the options it was last held under."""

    def _session(self, client):
        return client.post("/chat/v1/chat/sessions", json={}).json()["id"]

    def test_save_message_round_trips_verbosity(self, client_with_auth):
        session_id = self._session(client_with_auth)

        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={
                "id": "m1",
                "role": "user",
                "content": "hello",
                "verbosity": "detailed",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["verbosity"] == "detailed"

        detail = client_with_auth.get(f"/chat/v1/chat/sessions/{session_id}")
        assert detail.status_code == 200
        assert detail.json()["messages"][0]["verbosity"] == "detailed"

    def test_omitted_verbosity_is_null(self, client_with_auth):
        """Messages predating the column read back as NULL, which the client resolves to the
        user's own default rather than to the built-in one."""
        session_id = self._session(client_with_auth)

        resp = client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={"id": "m1", "role": "user", "content": "hello"},
        )
        assert resp.status_code == 200
        assert resp.json()["verbosity"] is None

    def test_fork_preserves_verbosity(self, client_with_auth, test_db):
        """A fork is a copy of the conversation, so it has to reopen under the same options."""
        session_id = self._session(client_with_auth)
        client_with_auth.post(
            f"/chat/v1/chat/sessions/{session_id}/messages",
            json={
                "id": "m1",
                "role": "user",
                "content": "hello",
                "verbosity": "detailed",
                "literature_backend": "europepmc",
            },
        )
        client_with_auth.put(f"/chat/v1/chat/sessions/{session_id}/share", json={"shared": True})

        forked = client_with_auth.post(f"/chat/v1/chat/sessions/{session_id}/fork")
        assert forked.status_code == 200

        detail = client_with_auth.get(f"/chat/v1/chat/sessions/{forked.json()['id']}")
        message = detail.json()["messages"][0]
        assert message["verbosity"] == "detailed"
        assert message["literature_backend"] == "europepmc"


@pytest.fixture
def client_as_service(test_db):
    """A client whose caller is the service identity rather than a person."""

    async def mock_auth():
        return "mcp-tool"

    app.dependency_overrides[auth_required] = mock_auth
    with patch(
        "genetics_mcp_server.routers.chat_history.get_chat_history_db", return_value=test_db
    ):
        with TestClient(app) as client:
            yield client
    app.dependency_overrides.clear()


@pytest.fixture
def client_as_anonymous(test_db):
    """A client of a deployment with REQUIRE_AUTH off, where every caller is the same."""

    async def mock_auth():
        return "anonymous"

    app.dependency_overrides[auth_required] = mock_auth
    with patch(
        "genetics_mcp_server.routers.chat_history.get_chat_history_db", return_value=test_db
    ):
        with TestClient(app) as client:
            yield client
    app.dependency_overrides.clear()


class TestMemoryEndpoints:
    """PUT /chat/sessions/{id}/pin. The digest itself is covered in
    TestProjectMemoryEndpoint."""

    USER = "test@example.com"

    def _seed(self, test_db, title, user=USER):
        return seed_session(test_db, user, title)

    def test_pin_toggles_and_unpins(self, client_with_auth, test_db):
        session = self._seed(test_db, "APOE and LDL")

        response = client_with_auth.put(
            f"/chat/v1/chat/sessions/{session.id}/pin", json={"pinned": True}
        )
        assert response.status_code == 200
        assert response.json() == {"id": session.id, "pinned": True}
        assert test_db.get_session(session.id, self.USER).pinned_at is not None

        response = client_with_auth.put(
            f"/chat/v1/chat/sessions/{session.id}/pin", json={"pinned": False}
        )
        assert response.json() == {"id": session.id, "pinned": False}
        assert test_db.get_session(session.id, self.USER).pinned_at is None

    def test_pinning_someone_elses_session_is_not_found(self, client_with_auth, test_db):
        """404, never 403: a 403 would confirm the id names a real conversation."""
        session = self._seed(test_db, "Theirs", user="other@example.com")

        response = client_with_auth.put(
            f"/chat/v1/chat/sessions/{session.id}/pin", json={"pinned": True}
        )

        assert response.status_code == 404
        assert test_db.get_session(session.id, "other@example.com").pinned_at is None

    def test_a_secret_session_id_has_no_row_to_pin(self, client_with_auth):
        response = client_with_auth.put(
            "/chat/v1/chat/sessions/8f14e45f-ceea-467a-9575-2b3a9e2f0d11/pin",
            json={"pinned": True},
        )

        assert response.status_code == 404

    def test_a_service_identity_owns_no_session_to_pin(self, client_as_service, test_db):
        session = self._seed(test_db, "Theirs")

        response = client_as_service.put(
            f"/chat/v1/chat/sessions/{session.id}/pin", json={"pinned": True}
        )

        assert response.status_code == 404

    def test_an_anonymous_caller_may_not_pin_its_own_session(self, client_as_anonymous, test_db):
        """`anonymous` owns rows with REQUIRE_AUTH off, so ownership is not the refusal —
        naming no person is: it has no memory for a pin to steer."""
        session = self._seed(test_db, "Ours, collectively", user="anonymous")

        response = client_as_anonymous.put(
            f"/chat/v1/chat/sessions/{session.id}/pin", json={"pinned": True}
        )

        assert response.status_code == 404
        assert test_db.get_session(session.id, "anonymous").pinned_at is None

    def test_the_session_list_carries_the_pin_state(self, client_with_auth, test_db):
        """The browser's pin star reads it from the list, not from a second request."""
        session = self._seed(test_db, "APOE and LDL")

        listed = client_with_auth.get("/chat/v1/chat/sessions").json()
        assert listed[0]["pinned"] is False

        test_db.set_pinned(session.id, self.USER, True)
        listed = client_with_auth.get("/chat/v1/chat/sessions").json()
        assert listed[0]["pinned"] is True


class TestProjectMemoryEndpoint:
    """GET /chat/v1/projects/{id}/memory."""

    USER = "test@example.com"

    def _settings(self, llm_config_db):
        return patch(
            "genetics_mcp_server.memory_gate.get_llm_config_db", return_value=llm_config_db
        )

    def _project(self, test_db, user=USER, name="IBD"):
        return test_db.create_project(user, name)

    def _seed(self, test_db, project_id, title, user=USER):
        return seed_session(test_db, user, title, project_id=project_id)

    def test_memory_is_disabled_until_the_user_opts_in(
        self, client_with_auth, test_db, llm_config_db
    ):
        project = self._project(test_db)
        self._seed(test_db, project.id, "APOE and LDL")

        with self._settings(llm_config_db):
            data = client_with_auth.get(f"/chat/v1/projects/{project.id}/memory").json()

        assert data["enabled"] is False
        # the preview is served anyway, so the dialog can show what would be remembered
        assert "APOE and LDL" in data["digest"]

    def test_enabled_reflects_the_setting(self, client_with_auth, test_db, llm_config_db):
        project = self._project(test_db)
        llm_config_db.save_user_setting(
            user_id=self.USER, setting_key="chat_memory", setting_value="on"
        )

        with self._settings(llm_config_db):
            data = client_with_auth.get(f"/chat/v1/projects/{project.id}/memory").json()
        assert data["enabled"] is True

        llm_config_db.save_user_setting(
            user_id=self.USER, setting_key="chat_memory", setting_value="off"
        )
        with self._settings(llm_config_db):
            data = client_with_auth.get(f"/chat/v1/projects/{project.id}/memory").json()
        assert data["enabled"] is False

    def test_sessions_agree_with_the_digest(self, client_with_auth, test_db, llm_config_db):
        project = self._project(test_db)
        first = self._seed(test_db, project.id, "APOE and LDL")
        second = self._seed(test_db, project.id, "T2D endpoints")
        test_db.set_pinned(first.id, self.USER, True)

        with self._settings(llm_config_db):
            data = client_with_auth.get(f"/chat/v1/projects/{project.id}/memory").json()

        assert [s["id"] for s in data["sessions"]] == [
            row["id"]
            for row in test_db.get_recent_sessions_for_digest(self.USER, 20, project_id=project.id)
        ]
        assert {s["id"] for s in data["sessions"]} == {first.id, second.id}
        for session in data["sessions"]:
            assert session["title"] in data["digest"]
            assert session["created_at"]
        assert {s["id"]: s["pinned"] for s in data["sessions"]} == {
            first.id: True,
            second.id: False,
        }

    def test_char_cap_is_the_renderer_s_own_limit(self, client_with_auth, test_db, llm_config_db):
        from genetics_mcp_server.memory_digest import MAX_DIGEST_CHARS

        project = self._project(test_db)
        with self._settings(llm_config_db):
            data = client_with_auth.get(f"/chat/v1/projects/{project.id}/memory").json()

        assert data["char_cap"] == MAX_DIGEST_CHARS

    def test_session_cap_is_the_gate_s_own_window(self, client_with_auth, test_db, llm_config_db):
        from genetics_mcp_server.memory_gate import MEMORY_PROJECT_SESSION_CAP

        project = self._project(test_db)
        with self._settings(llm_config_db):
            data = client_with_auth.get(f"/chat/v1/projects/{project.id}/memory").json()

        assert data["session_cap"] == MEMORY_PROJECT_SESSION_CAP

    def test_a_pinned_session_in_another_project_is_absent(
        self, client_with_auth, test_db, llm_config_db
    ):
        """The digest is scoped to the project: a pin in another project must not leak
        into this one's digest."""
        project = self._project(test_db, name="IBD")
        other_project = self._project(test_db, name="pQTL")
        in_project = self._seed(test_db, project.id, "APOE and LDL")
        elsewhere = self._seed(test_db, other_project.id, "Somewhere else")
        test_db.set_pinned(elsewhere.id, self.USER, True)

        with self._settings(llm_config_db):
            data = client_with_auth.get(f"/chat/v1/projects/{project.id}/memory").json()

        assert {s["id"] for s in data["sessions"]} == {in_project.id}

    def test_another_users_project_is_not_found(self, client_with_auth, test_db, llm_config_db):
        project = test_db.create_project("other@example.com", "Theirs")

        with self._settings(llm_config_db):
            response = client_with_auth.get(f"/chat/v1/projects/{project.id}/memory")

        assert response.status_code == 404

    def test_a_missing_project_is_not_found(self, client_with_auth, llm_config_db):
        with self._settings(llm_config_db):
            response = client_with_auth.get("/chat/v1/projects/does-not-exist/memory")

        assert response.status_code == 404

    def test_a_service_identity_has_no_memory(self, client_as_service, test_db, llm_config_db):
        project = test_db.create_project(self.USER, "IBD")

        with self._settings(llm_config_db):
            response = client_as_service.get(f"/chat/v1/projects/{project.id}/memory")

        assert response.status_code == 404

    def test_an_anonymous_caller_has_no_memory(self, client_as_anonymous, test_db, llm_config_db):
        project = test_db.create_project("anonymous", "Shared")

        with self._settings(llm_config_db):
            response = client_as_anonymous.get(f"/chat/v1/projects/{project.id}/memory")

        assert response.status_code == 404


class TestProjectEndpoints:
    """GET/POST /projects, PUT/DELETE /projects/{id}, GET /projects/{id}/sessions, and
    PUT /chat/sessions/{id}/project."""

    USER = "test@example.com"

    def test_create_and_list_project(self, client_with_auth):
        created = client_with_auth.post("/chat/v1/projects", json={"name": "IBD"})
        assert created.status_code == 200
        body = created.json()
        assert body["name"] == "IBD"
        assert body["created_at"]
        assert body["updated_at"]
        assert body["last_activity_at"] is None
        assert body["session_count"] == 0

        listed = client_with_auth.get("/chat/v1/projects").json()
        assert [p["id"] for p in listed] == [body["id"]]

        client_with_auth.post("/chat/v1/chat/sessions", json={"project_id": body["id"]})
        listed = client_with_auth.get("/chat/v1/projects").json()
        assert listed[0]["session_count"] == 1

    def test_a_blank_name_is_rejected(self, client_with_auth):
        response = client_with_auth.post("/chat/v1/projects", json={"name": "   "})
        assert response.status_code == 400

    def test_creating_past_the_cap_is_rejected(self, client_with_auth):
        for i in range(20):
            response = client_with_auth.post("/chat/v1/projects", json={"name": f"P{i}"})
            assert response.status_code == 200

        response = client_with_auth.post("/chat/v1/projects", json={"name": "P20"})
        assert response.status_code == 400

    def test_rename_project(self, client_with_auth):
        project_id = client_with_auth.post("/chat/v1/projects", json={"name": "IBD"}).json()["id"]

        response = client_with_auth.put(
            f"/chat/v1/projects/{project_id}", json={"name": "IBD renamed"}
        )
        assert response.status_code == 200
        assert response.json()["name"] == "IBD renamed"

    def test_rename_to_a_blank_name_is_rejected(self, client_with_auth):
        project_id = client_with_auth.post("/chat/v1/projects", json={"name": "IBD"}).json()["id"]

        response = client_with_auth.put(f"/chat/v1/projects/{project_id}", json={"name": ""})
        assert response.status_code == 400

    def test_renaming_someone_elses_project_is_not_found(self, client_with_auth, test_db):
        project = test_db.create_project("other@example.com", "Theirs")

        response = client_with_auth.put(
            f"/chat/v1/projects/{project.id}", json={"name": "Mine now"}
        )

        assert response.status_code == 404

    def test_delete_project_unfiles_its_sessions(self, client_with_auth, test_db):
        project_id = client_with_auth.post("/chat/v1/projects", json={"name": "IBD"}).json()["id"]
        session_id = client_with_auth.post(
            "/chat/v1/chat/sessions", json={"project_id": project_id}
        ).json()["id"]

        response = client_with_auth.delete(f"/chat/v1/projects/{project_id}")
        assert response.status_code == 200
        assert response.json() == {"deleted": True}

        assert test_db.get_session(session_id, self.USER).project_id is None
        assert client_with_auth.get("/chat/v1/projects").json() == []

    def test_delete_with_sessions_removes_them_too(self, client_with_auth, test_db):
        project_id = client_with_auth.post("/chat/v1/projects", json={"name": "IBD"}).json()["id"]
        session_id = client_with_auth.post(
            "/chat/v1/chat/sessions", json={"project_id": project_id}
        ).json()["id"]

        response = client_with_auth.delete(
            f"/chat/v1/projects/{project_id}", params={"with_sessions": "true"}
        )
        assert response.status_code == 200

        assert test_db.get_session(session_id, self.USER) is None

    def test_deleting_someone_elses_project_is_not_found(self, client_with_auth, test_db):
        project = test_db.create_project("other@example.com", "Theirs")

        response = client_with_auth.delete(f"/chat/v1/projects/{project.id}")

        assert response.status_code == 404

    def test_project_sessions_listing(self, client_with_auth):
        project_id = client_with_auth.post("/chat/v1/projects", json={"name": "IBD"}).json()["id"]
        in_project = client_with_auth.post(
            "/chat/v1/chat/sessions", json={"project_id": project_id}
        ).json()["id"]
        client_with_auth.post("/chat/v1/chat/sessions", json={})  # unfiled

        listed = client_with_auth.get(f"/chat/v1/projects/{project_id}/sessions").json()

        assert [s["id"] for s in listed] == [in_project]
        assert listed[0]["project_id"] == project_id

    def test_listing_sessions_of_someone_elses_project_is_not_found(
        self, client_with_auth, test_db
    ):
        project = test_db.create_project("other@example.com", "Theirs")

        response = client_with_auth.get(f"/chat/v1/projects/{project.id}/sessions")

        assert response.status_code == 404

    def test_create_session_in_a_project(self, client_with_auth):
        project_id = client_with_auth.post("/chat/v1/projects", json={"name": "IBD"}).json()["id"]

        response = client_with_auth.post("/chat/v1/chat/sessions", json={"project_id": project_id})

        assert response.status_code == 200
        assert response.json()["project_id"] == project_id

    def test_create_session_in_someone_elses_project_is_not_found(self, client_with_auth, test_db):
        project = test_db.create_project("other@example.com", "Theirs")

        response = client_with_auth.post("/chat/v1/chat/sessions", json={"project_id": project.id})

        assert response.status_code == 404

    def test_move_session_into_a_project_and_unfile_it(self, client_with_auth, test_db):
        project_id = client_with_auth.post("/chat/v1/projects", json={"name": "IBD"}).json()["id"]
        session_id = client_with_auth.post("/chat/v1/chat/sessions", json={}).json()["id"]

        response = client_with_auth.put(
            f"/chat/v1/chat/sessions/{session_id}/project",
            json={"project_id": project_id},
        )
        assert response.status_code == 200
        assert response.json() == {"id": session_id, "project_id": project_id}
        assert test_db.get_session(session_id, self.USER).project_id == project_id

        response = client_with_auth.put(
            f"/chat/v1/chat/sessions/{session_id}/project",
            json={"project_id": None},
        )
        assert response.status_code == 200
        assert response.json() == {"id": session_id, "project_id": None}
        assert test_db.get_session(session_id, self.USER).project_id is None

    def test_moving_a_session_into_someone_elses_project_is_not_found(
        self, client_with_auth, test_db
    ):
        session_id = client_with_auth.post("/chat/v1/chat/sessions", json={}).json()["id"]
        foreign_project = test_db.create_project("other@example.com", "Theirs")

        response = client_with_auth.put(
            f"/chat/v1/chat/sessions/{session_id}/project",
            json={"project_id": foreign_project.id},
        )

        assert response.status_code == 404
        assert test_db.get_session(session_id, self.USER).project_id is None

    def test_moving_someone_elses_session_is_not_found(self, client_with_auth, test_db):
        session = test_db.create_session("other@example.com")

        response = client_with_auth.put(
            f"/chat/v1/chat/sessions/{session.id}/project",
            json={"project_id": None},
        )

        assert response.status_code == 404

    def test_a_service_identity_cannot_file_a_session_into_a_project(
        self, client_as_service, test_db
    ):
        """Same gate the pin endpoint carries: a shared identity must not steer a
        digest that is not theirs, and filing a session does exactly that."""
        session = test_db.create_session("mcp-tool")
        response = client_as_service.put(
            f"/chat/v1/chat/sessions/{session.id}/project",
            json={"project_id": None},
        )
        assert response.status_code == 404

    def test_an_anonymous_caller_cannot_file_a_session_into_a_project(
        self, client_as_anonymous, test_db
    ):
        session = test_db.create_session("anonymous")
        response = client_as_anonymous.put(
            f"/chat/v1/chat/sessions/{session.id}/project",
            json={"project_id": None},
        )
        assert response.status_code == 404

    def test_a_service_identity_cannot_list_projects(self, client_as_service):
        assert client_as_service.get("/chat/v1/projects").status_code == 404

    def test_an_anonymous_caller_cannot_create_a_project(self, client_as_anonymous):
        response = client_as_anonymous.post("/chat/v1/projects", json={"name": "Shared"})
        assert response.status_code == 404

    def test_a_non_owner_shared_read_has_no_project_id(self, test_db):
        """The DB layer nulls project_id for a shared non-owner read; the router must
        pass that null through rather than re-populating it."""
        project = test_db.create_project(self.USER, "IBD")
        session = test_db.create_session(self.USER, project_id=project.id)
        test_db.set_shared(session.id, self.USER, True)

        async def mock_auth():
            return "other@example.com"

        app.dependency_overrides[auth_required] = mock_auth
        try:
            with patch(
                "genetics_mcp_server.routers.chat_history.get_chat_history_db",
                return_value=test_db,
            ):
                with TestClient(app) as other_client:
                    response = other_client.get(f"/chat/v1/chat/sessions/{session.id}")
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 200
        assert response.json()["project_id"] is None
        assert response.json()["is_owner"] is False
