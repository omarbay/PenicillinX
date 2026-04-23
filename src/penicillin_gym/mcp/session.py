"""Session manager for fermentation environments.

Provides UUID-keyed sessions with TTL expiry, used by MCP tools
and (later) REST API to manage multiple concurrent simulations.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Callable, Dict, List, Optional

from penicillin_gym.sim.api import SimulationConfig
from penicillin_gym.env.gym import FermentationEnv
from penicillin_gym.env.rewards import RewardFn


class SessionManager:
    """Thread-safe manager for named FermentationEnv sessions.

    Each session has a UUID, a FermentationEnv, and a TTL.
    Expired sessions are cleaned up on access or via cleanup_expired().
    """

    def __init__(
        self,
        max_sessions: int = 100,
        ttl_seconds: float = 3600,
        clock: Optional[Callable[[], float]] = None,
    ):
        """Create a SessionManager.

        Args:
            max_sessions: Maximum number of concurrent sessions.
            ttl_seconds: Session TTL in seconds.
            clock: Callable returning monotonic time. Defaults to
                ``time.monotonic``. Inject a mock for deterministic tests.
        """
        self._max_sessions = max_sessions
        self._ttl_seconds = ttl_seconds
        self._clock: Callable[[], float] = clock or time.monotonic
        self._lock = threading.Lock()
        self._sessions: Dict[str, _SessionEntry] = {}

    def create(
        self,
        config: Optional[SimulationConfig] = None,
        reward_fn: Optional[RewardFn] = None,
        seed: Optional[int] = None,
        **overrides,
    ) -> str:
        """Create a new session with a FermentationEnv.

        The env is created but NOT reset — call reset via the env.

        Args:
            config: Simulation configuration.
            reward_fn: Reward function for the env.
            seed: Random seed.
            **overrides: Override SimulationConfig fields.

        Returns:
            UUID session ID.

        Raises:
            RuntimeError: If max_sessions limit is reached.
        """
        with self._lock:
            self._cleanup_expired_locked()
            if len(self._sessions) >= self._max_sessions:
                raise RuntimeError(
                    f"Max sessions ({self._max_sessions}) reached. "
                    "Delete old sessions first."
                )
            session_id = uuid.uuid4().hex
            env = FermentationEnv(
                config=config, reward_fn=reward_fn, seed=seed, **overrides
            )
            self._sessions[session_id] = _SessionEntry(
                env=env, created_at=self._clock()
            )
            return session_id

    def get(self, session_id: str) -> FermentationEnv:
        """Get the FermentationEnv for a session.

        Raises:
            KeyError: If session not found or expired.
        """
        with self._lock:
            entry = self._sessions.get(session_id)
            if entry is None:
                raise KeyError(f"Session {session_id!r} not found.")
            if self._is_expired(entry):
                del self._sessions[session_id]
                raise KeyError(f"Session {session_id!r} has expired.")
            entry.last_accessed = self._clock()
            return entry.env

    def delete(self, session_id: str) -> None:
        """Delete a session.

        Raises:
            KeyError: If session not found.
        """
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session {session_id!r} not found.")
            del self._sessions[session_id]

    def list_sessions(self) -> List[Dict]:
        """List all active (non-expired) sessions.

        Returns:
            List of dicts with session_id, created_at, last_accessed, done.
        """
        with self._lock:
            self._cleanup_expired_locked()
            result = []
            for sid, entry in self._sessions.items():
                result.append({
                    "session_id": sid,
                    "created_at": entry.created_at,
                    "last_accessed": entry.last_accessed,
                    "done": entry.env.done,
                })
            return result

    def cleanup_expired(self) -> int:
        """Remove all expired sessions.

        Returns:
            Number of sessions removed.
        """
        with self._lock:
            return self._cleanup_expired_locked()

    def _cleanup_expired_locked(self) -> int:
        """Remove expired sessions (must hold lock)."""
        expired = [
            sid for sid, entry in self._sessions.items()
            if self._is_expired(entry)
        ]
        for sid in expired:
            del self._sessions[sid]
        return len(expired)

    def _is_expired(self, entry: _SessionEntry) -> bool:
        return (self._clock() - entry.last_accessed) > self._ttl_seconds


class _SessionEntry:
    """Internal: holds an env and its timestamps."""

    __slots__ = ("env", "created_at", "last_accessed")

    def __init__(self, env: FermentationEnv, created_at: float):
        self.env = env
        self.created_at = created_at
        self.last_accessed = created_at
