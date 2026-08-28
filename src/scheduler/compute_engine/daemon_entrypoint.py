"""Compute Engine VM Daemon entrypoint script.

Starts the Uvicorn web server hosting the FastAPI Scheduler Control Plane API on port 8080.
Can be executed directly or run under systemd on the Compute Engine VM.
"""

import argparse
import os
import sys
import uvicorn

from .daemon import VMSchedulerDaemon, create_vm_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Compute Engine Scheduler Daemon")
    parser.add_argument("--host", default="0.0.0.0", help="Binding host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on (default: 8080)")
    parser.add_argument("--state-dir", default=os.getenv("STATE_DIR", "/opt/ml-scheduler"), help="Path to state YAML directory")
    args = parser.parse_args()

    daemon = VMSchedulerDaemon(state_dir=args.state_dir)
    app = create_vm_app(daemon=daemon)

    print(f"Starting ML Scheduler Daemon on {args.host}:{args.port} (state_dir={args.state_dir})...")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
