"""Tests for orchestrator.session.SessionManager."""

import pytest

from penicillin_gym.mcp.session import SessionManager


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
    """TTL tests use injected mock clock — no time.sleep required."""

    def test_expired_session_not_accessible(self):
        """Session becomes inaccessible after TTL elapses (mock clock, no sleep)."""
        fake_time = [0.0]

        def mock_clock():
            return fake_time[0]

        sm = SessionManager(max_sessions=5, ttl_seconds=60.0, clock=mock_clock)
        sid = sm.create(seed=42)

        # Before TTL: accessible
        assert sm.get(sid) is not None

        # Advance clock past TTL
        fake_time[0] = 120.0
        with pytest.raises(KeyError):
            sm.get(sid)

    def test_cleanup_expired(self):
        """cleanup_expired() removes only sessions past TTL (mock clock)."""
        fake_time = [0.0]

        def mock_clock():
            return fake_time[0]

        sm = SessionManager(max_sessions=5, ttl_seconds=30.0, clock=mock_clock)
        sid1 = sm.create(seed=1)
        fake_time[0] = 20.0
        sid2 = sm.create(seed=2)

        # Advance clock: sid1 is past TTL (0 + 30 = 30 < 45), sid2 is not (20 + 30 = 50 > 45)
        fake_time[0] = 45.0
        removed = sm.cleanup_expired()
        assert removed == 1  # only sid1 expired

        remaining = {s["session_id"] for s in sm.list_sessions()}
        assert sid2 in remaining
        assert sid1 not in remaining

    def test_session_ttl_resets_on_access(self):
        """Accessing a session resets its TTL clock."""
        fake_time = [0.0]

        def mock_clock():
            return fake_time[0]

        sm = SessionManager(max_sessions=5, ttl_seconds=30.0, clock=mock_clock)
        sid = sm.create(seed=42)

        # Access at t=25 (before first TTL expires)
        fake_time[0] = 25.0
        sm.get(sid)  # resets last_accessed to 25

        # Advance to t=50 — would expire if last_accessed was 0 (0+30=30 < 50)
        # but last_accessed=25 so TTL deadline is 55 > 50 → still valid
        fake_time[0] = 50.0
        assert sm.get(sid) is not None

        # Access at t=50 also refreshes TTL to 50, so expire only after t > 80
        fake_time[0] = 81.0
        with pytest.raises(KeyError):
            sm.get(sid)


class TestConcurrentAccess:
    """Thread safety of SessionManager under concurrent load."""

    def test_concurrent_get(self):
        """Multiple threads can read the same session simultaneously."""
        import concurrent.futures

        sm = SessionManager(max_sessions=20, ttl_seconds=3600)
        sid = sm.create(seed=42)

        errors = []

        def read_session():
            try:
                env = sm.get(sid)
                assert env is not None
            except Exception as e:
                errors.append(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(read_session) for _ in range(16)]
            concurrent.futures.wait(futures)

        assert not errors, f"Concurrent read errors: {errors}"

    def test_concurrent_create_respects_max(self):
        """Concurrent creates respect the max_sessions cap without data corruption."""
        import concurrent.futures

        max_s = 10
        sm = SessionManager(max_sessions=max_s, ttl_seconds=3600)

        created = []
        errors = []

        def try_create(seed):
            try:
                sid = sm.create(seed=seed)
                created.append(sid)
            except RuntimeError:
                pass  # max sessions hit — expected
            except Exception as e:
                errors.append(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_s * 2) as pool:
            futures = [pool.submit(try_create, i) for i in range(max_s * 2)]
            concurrent.futures.wait(futures)

        assert not errors, f"Unexpected errors: {errors}"
        assert len(sm.list_sessions()) <= max_s

    def test_concurrent_delete_does_not_corrupt(self):
        """Deleting a session while another thread reads it is safe (KeyError only)."""
        import concurrent.futures

        sm = SessionManager(max_sessions=20, ttl_seconds=3600)
        sid = sm.create(seed=42)

        def delete_it():
            try:
                sm.delete(sid)
            except KeyError:
                pass  # already deleted by another thread

        def read_it():
            try:
                sm.get(sid)
            except KeyError:
                pass  # already deleted — expected

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(delete_it if i % 2 == 0 else read_it)
                       for i in range(8)]
            concurrent.futures.wait(futures)
        # If no exceptions were raised beyond KeyError, the test passes
