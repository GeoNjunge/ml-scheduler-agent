from __future__ import annotations

"""Production environment configuration and GCP service dependency factory."""

from dataclasses import dataclass, field
import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class ProductionConfig:
    """Production and local execution configuration parameters."""

    # GCP Project & Region
    project_id: str = field(
        default_factory=lambda: os.getenv("GCP_PROJECT_ID", "ml-scheduler-demo-project")
    )
    region: str = field(
        default_factory=lambda: os.getenv("GCP_REGION", "us-central1")
    )

    # Cloud Pub/Sub
    pubsub_topic_id: str = field(
        default_factory=lambda: os.getenv("PUBSUB_TOPIC_ID", "ml-scheduler-events")
    )
    pubsub_subscription_id: str = field(
        default_factory=lambda: os.getenv("PUBSUB_SUBSCRIPTION_ID", "ml-scheduler-events-sub")
    )

    # Cloud Firestore
    firestore_database_id: str = field(
        default_factory=lambda: os.getenv("FIRESTORE_DATABASE_ID", "(default)")
    )

    # Workload Target (simulator vs gcp_vm)
    workload_backend: str = field(
        default_factory=lambda: os.getenv("WORKLOAD_BACKEND", "simulator").lower()
    )
    vm_base_url: str = field(
        default_factory=lambda: os.getenv("GCP_VM_BASE_URL", "http://127.0.0.1:8080")
    )
    vm_auth_token: Optional[str] = field(
        default_factory=lambda: os.getenv("GCP_VM_AUTH_TOKEN")
    )

    # Cloud Workflows
    workflows_location: str = field(
        default_factory=lambda: os.getenv("WORKFLOWS_LOCATION", "us-central1")
    )

    # Gemini & Google ADK
    gemini_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY")
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    )

    # Web Server & Observability
    host: str = field(
        default_factory=lambda: os.getenv("HOST", "0.0.0.0")
    )
    port: int = field(
        default_factory=lambda: int(os.getenv("PORT", "8000"))
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper()
    )

    # Mock vs Live Cloud Service Flag
    use_mock_cloud_services: bool = field(
        default_factory=lambda: os.getenv("USE_MOCK_CLOUD_SERVICES", "true").lower() in ("true", "1", "yes")
    )

    def to_dict(self, redact_secrets: bool = True) -> Dict[str, Any]:
        """Convert configuration to dictionary, optionally redacting sensitive credentials."""
        return {
            "project_id": self.project_id,
            "region": self.region,
            "pubsub_topic_id": self.pubsub_topic_id,
            "pubsub_subscription_id": self.pubsub_subscription_id,
            "firestore_database_id": self.firestore_database_id,
            "workload_backend": self.workload_backend,
            "vm_base_url": self.vm_base_url,
            "vm_auth_token": "***REDACTED***" if (redact_secrets and self.vm_auth_token) else self.vm_auth_token,
            "workflows_location": self.workflows_location,
            "gemini_api_key": "***REDACTED***" if (redact_secrets and self.gemini_api_key) else self.gemini_api_key,
            "gemini_model": self.gemini_model,
            "host": self.host,
            "port": self.port,
            "log_level": self.log_level,
            "use_mock_cloud_services": self.use_mock_cloud_services,
        }


def get_config() -> ProductionConfig:
    """Retrieve runtime production configuration from environment variables."""
    return ProductionConfig()


def check_subsystem_health(
    backend: Optional[Any] = None,
    storage: Optional[Any] = None,
    pubsub: Optional[Any] = None,
    workflow: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run diagnostic checks on all core subsystems."""
    diagnostics = {
        "status": "healthy",
        "components": {
            "control_plane": "healthy",
            "backend": "healthy",
            "storage": "healthy",
            "pubsub": "healthy",
            "workflows": "healthy",
        },
        "details": {},
    }

    # 1. Backend diagnostic
    if backend is not None:
        try:
            if hasattr(backend, "get_cluster_state"):
                state = backend.get_cluster_state()
            elif hasattr(backend, "inspect_cluster"):
                state = backend.inspect_cluster()
            else:
                raise AttributeError("Backend does not implement cluster state inspection")
            diagnostics["details"]["backend_nodes_count"] = len(state.resources)
            diagnostics["details"]["backend_jobs_count"] = len(state.jobs)
        except Exception as e:
            diagnostics["components"]["backend"] = f"degraded: {str(e)}"
            diagnostics["status"] = "degraded"

    # 2. Storage diagnostic
    if storage is not None:
        try:
            if hasattr(storage, "jobs"):
                jobs = storage.jobs.list_jobs()
                diagnostics["details"]["persisted_jobs_count"] = len(jobs)
        except Exception as e:
            diagnostics["components"]["storage"] = f"degraded: {str(e)}"
            diagnostics["status"] = "degraded"

    # 3. Pub/Sub diagnostic
    if pubsub is not None:
        try:
            if hasattr(pubsub, "is_connected"):
                is_conn = pubsub.is_connected()
                if not is_conn:
                    diagnostics["components"]["pubsub"] = "disconnected"
                    diagnostics["status"] = "degraded"
        except Exception as e:
            diagnostics["components"]["pubsub"] = f"degraded: {str(e)}"
            diagnostics["status"] = "degraded"

    return diagnostics
