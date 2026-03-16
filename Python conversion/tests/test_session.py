"""Tests for orchestrator.session.SessionManager."""

import pytest

from orchestrator.session import SessionManager


@pytest.fixture
def sm():
    return SessionManager(max_sessions=5, ttl_seconds=3600)


class TestCreateAndGet:
    def test_create_returns_id(self, sm):
        sid = sm.create(seed=42)
        assert isinstance(sid, str)
        assert len(sid) == 32  # uuid hex

    def test_get_returns_env(self, sm):
        sid = sm.create(seed=42)
        env = sm.get(sid)
        assert env is not None

    def test_get_unknown_raises(self, sm):
        with pytest.raises(KeyError):
            sm.get("nonexistent")

    def test_max_sessions_enforced(self, sm):
        for i in range(5):
            sm.create(seed=i)
        with pytest.raises(RuntimeError, match="Max sessions"):
            sm.create(seed=99)


class TestDelete:
    def test_delete_works(self, sm):
        sid = sm.create(seed=42)
        sm.delete(sid)
        with pytest.raises(KeyError):
            sm.get(sid)

    def test_delete_unknown_raises(self, sm):
        with pytest.raises(KeyError):
            sm.delete("nonexistent")


class TestListSessions:
    def test_empty(self, sm):
        assert sm.list_sessions() == []

    def test_lists_created(self, sm):
        sid1 = sm.create(seed=1)
        sid2 = sm.create(seed=2)
        sessions = sm.list_sessions()
        ids = {s["session_id"] for s in sessions}
        assert sid1 in ids
        assert sid2 in ids


class TestTTL:
    def test_expired_session_not_accessible(self):
        sm = SessionManager(max_sessions=5, ttl_seconds=0)
        sid = sm.create(seed=42)
        # TTL=0 means immediately expired on next access
        import time
        time.sleep(0.01)
        with pytest.raises(KeyError):
            sm.get(sid)

    def test_cleanup_expired(self):
        sm = SessionManager(max_sessions=5, ttl_seconds=0)
        sm.create(seed=1)
        sm.create(seed=2)
        import time
        time.sleep(0.01)
        # cleanup_expired may remove sessions that expired between calls;
        # the exact count depends on timing, so just verify all are gone
        sm.cleanup_expired()
        assert sm.list_sessions() == []
