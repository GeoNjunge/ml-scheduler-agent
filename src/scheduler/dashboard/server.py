from __future__ import annotations

"""Standalone Uvicorn server entrypoint for the Observability Dashboard."""

import argparse
import logging
import os
import sys

import uvicorn

from .app import create_dashboard_app
from .state_manager import DashboardStateManager
from ..control_plane.factory import get_backend
from ..control_plane.scheduler import DeterministicScheduler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("scheduler.dashboard.server")


def main() -> None:
    """Parse CLI arguments and launch the dashboard web server."""
    parser = argparse.ArgumentParser(
        description="Autonomous ML Workload Scheduler - Observability Dashboard & Multimodal UX Engine"
    )
    parser.add_argument(
        "--host",
        default=os.getenv("DASHBOARD_HOST", "0.0.0.0"),
        help="Host interface to bind the dashboard web server (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("DASHBOARD_PORT", "8000")),
        help="Port to bind the dashboard web server (default: 8000)",
    )
    parser.add_argument(
        "--backend",
        default=os.getenv("WORKLOAD_BACKEND", "registry"),
        choices=["simulator", "gcp_vm", "registry", "local", "mock"],
        help="Workload backend target to inspect and control (default: registry)",
    )
    parser.add_argument(
        "--vm-url",
        default=os.getenv("GCP_VM_BASE_URL", "http://127.0.0.1:8080"),
        help="Base URL for Compute Engine VM daemon if backend=gcp_vm or registry",
    )

    args = parser.parse_args()

    logger.info(f"🚀 Initializing Observability Dashboard with backend={args.backend}...")
    if args.backend == "gcp_vm":
        backend = get_backend("gcp_vm", base_url=args.vm_url)
    elif args.backend in ("local", "mock"):
        backend = get_backend("simulator", seed_demo=True)
    elif args.backend == "simulator":
        backend = get_backend("simulator", seed_demo=True)
    else:
        backend = get_backend("registry", gcp_base_url=args.vm_url, seed_demo=True)



    scheduler = DeterministicScheduler(backend=backend)
    manager = DashboardStateManager(scheduler=scheduler)
    app = create_dashboard_app(state_manager=manager)

    logger.info(f"🌐 Starting Dashboard UI at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
