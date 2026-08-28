#!/usr/bin/env bash
# =============================================================================
# Startup script for Compute Engine VM Workload Target (/opt/ml-scheduler/)
# Installs dependencies and launches the VMSchedulerDaemon systemd service
# =============================================================================

set -euo pipefail

echo "==> [VM Startup] Initializing ML Scheduler Workload Node Daemon..."

# 1. Update and install prerequisites
apt-get update -y
apt-get install -y python3-pip python3-venv git curl

# 2. Create target directory
mkdir -p /opt/ml-scheduler
cd /opt/ml-scheduler

# 3. Create virtual environment
python3 -m venv /opt/ml-scheduler/venv
/opt/ml-scheduler/venv/bin/pip install --upgrade pip fastapi uvicorn pydantic pyyaml httpx

# 4. Create systemd service unit for the daemon
cat << 'EOF' > /etc/systemd/system/ml-scheduler-daemon.service
[Unit]
Description=Autonomous ML Workload Scheduler VM Node Daemon
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/ml-scheduler
ExecStart=/opt/ml-scheduler/venv/bin/python3 -m scheduler.compute_engine.daemon --host 0.0.0.0 --port 8080
Restart=always
RestartSec=5
Environment=PYTHONPATH=/opt/ml-scheduler/src
Environment=PORT=8080
Environment=HOST=0.0.0.0

[Install]
WantedBy=multi-user.target
EOF

# 5. Reload systemd and start service
systemctl daemon-reload
systemctl enable ml-scheduler-daemon.service
systemctl restart ml-scheduler-daemon.service

echo "==> [VM Startup] Daemon service started successfully on port 8080."
