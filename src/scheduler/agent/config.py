"""Configuration and environment management for Google ADK + Gemini Agent."""

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class AgentConfig:
    """Agent runtime configuration."""

    api_key: Optional[str] = None
    model_name: str = "gemini-3.5-flash"
    use_mock: bool = False
    max_reasoning_steps: int = 10
    app_name: str = "ml_workload_scheduler"
    session_id: str = "default_session"
    user_id: str = "system_scheduler"

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Load configuration from environment variables."""
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
        backend = os.environ.get("WORKLOAD_BACKEND", "").strip().lower()
        use_mock_env = (
            backend in ("local", "mock")
            or os.environ.get("SCHEDULER_USE_MOCK_AGENT", "").lower() in ("true", "1", "yes")
        )
        use_mock = use_mock_env or (api_key is None or api_key.strip() == "")

        return cls(
            api_key=api_key,
            model_name=model_name,
            use_mock=use_mock,
        )
