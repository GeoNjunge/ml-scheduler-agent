#!/bin/bash
set -x

echo "==> [GCE Daemon Startup] Initializing environment..."
apt-get update && apt-get install -y python3-pip python3-psutil curl
pip3 install google-cloud-firestore psutil --break-system-packages || pip3 install google-cloud-firestore psutil

cat << 'EOF' > /opt/daemon.py
import os
import time
import signal
import multiprocessing
import urllib.request
import psutil
from google.cloud import firestore

db = firestore.Client()

def get_node_id():
    try:
        req = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/instance/attributes/NODE_ID",
            headers={"Metadata-Flavor": "Google"}
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            return resp.read().decode("utf-8").strip()
    except Exception:
        return os.environ.get("NODE_ID", "node-gpu-a100-1")

NODE_ID = get_node_id()
active_workers = {}

def consume_resources(ram_gb, cpu_cores, duration_sec):
    try:
        byte_count = int(max(0.1, ram_gb) * 1024 * 1024 * 1024)
        chunk = bytearray(byte_count)
        for idx in range(0, min(len(chunk), 10 * 1024 * 1024), 4096):
            chunk[idx] = 1
    except Exception:
        chunk = bytearray(1024 * 1024 * 100)

    end = time.time() + duration_sec
    while time.time() < end:
        _ = [i**2 for i in range(5000)]
        time.sleep(0.01)

def listen_and_heartbeat():
    print(f"Starting telemetry loop for {NODE_ID}...")
    while True:
        try:
            mem = psutil.virtual_memory()
            cpu_pct = psutil.cpu_percent(interval=1)
            cpu_cnt = psutil.cpu_count() or 2
            
            vram_cap = 80.0 if "a100" in NODE_ID.lower() else (16.0 if "t4" in NODE_ID.lower() else 256.0)
            ram_used = round(mem.used / (1024**3), 1)
            ram_cap = round(mem.total / (1024**3), 1)
            alloc_cpu = round((cpu_pct / 100.0) * cpu_cnt, 1)
            status = "SPIKE" if cpu_pct > 90.0 else ("BUSY" if mem.percent > 40 or len(active_workers) > 0 else "IDLE")

            # 1. Update live system metrics to Firestore
            db.collection("resources").document(NODE_ID).set({
                "id": NODE_ID,
                "node_id": NODE_ID,
                "allocated_cpu": alloc_cpu,
                "cpu_util_pct": cpu_pct,
                "cpu_utilization": cpu_pct,
                "vram_allocated_gb": min(vram_cap, ram_used),
                "vram_capacity_gb": vram_cap,
                "ram_used_gb": ram_used,
                "ram_capacity_gb": ram_cap,
                "status": status,
                "last_heartbeat": firestore.SERVER_TIMESTAMP
            }, merge=True)
            
            # 2. Check for assigned jobs or termination signals
            node_doc = db.collection("resources").document(NODE_ID).get().to_dict() or {}
            active_job_id = node_doc.get("active_job_id") or node_doc.get("current_job_id")
            
            if active_job_id and active_job_id not in active_workers:
                job_doc = db.collection("jobs").document(active_job_id).get().to_dict() or {}
                ram_req = float(job_doc.get("required_ram_gb") or job_doc.get("memory_required_gb") or 1.5)
                p = multiprocessing.Process(target=consume_resources, args=(ram_req, 2, 3600))
                p.daemon = True
                p.start()
                active_workers[active_job_id] = p
                print(f"[{NODE_ID}] Started worker for {active_job_id} ({ram_req}GB RAM, PID {p.pid})")
                
            # 3. Handle Preemption/Kill signals
            for job_id, proc in list(active_workers.items()):
                if job_id != active_job_id:
                    print(f"[{NODE_ID}] Preempting/Stopping worker for {job_id} (PID {proc.pid})")
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(timeout=1.0)
                    del active_workers[job_id]

        except Exception as e:
            print(f"[{NODE_ID}] Telemetry loop error: {e}")

        time.sleep(2)

if __name__ == "__main__":
    listen_and_heartbeat()
EOF

nohup python3 /opt/daemon.py > /var/log/daemon.log 2>&1 &
echo "==> [GCE Daemon Startup] Daemon started in background."
