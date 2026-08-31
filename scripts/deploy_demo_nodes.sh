#!/bin/bash
# =============================================================================
# Automated GCP Infrastructure Setup Script - Provision 3 Real GCE Demo Nodes
# Runs a real-time psutil Telemetry Daemon reporting directly to Firestore (/resources)
# =============================================================================

set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || echo "")}"
ZONE="${GCP_ZONE:-us-central1-a}"
SA_NAME="ml-scheduler-sa"

if [ -z "${PROJECT_ID}" ]; then
  echo "❌ ERROR: GCP_PROJECT_ID is not set. Run 'gcloud config set project <PROJECT_ID>' or export GCP_PROJECT_ID."
  exit 1
fi

echo "==============================================================================="
echo " 🚀 Provisioning 3 Real GCE Demo Nodes with Real-Time psutil Telemetry Daemon"
echo " Project: ${PROJECT_ID} | Zone: ${ZONE}"
echo "==============================================================================="

# Ensure Service Account has datastore user role for direct Firestore updates
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
if ! gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT_ID}" &>/dev/null; then
  echo "Creating service account: ${SA_EMAIL}..."
  gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="Autonomous ML Scheduler Runtime SA" \
    --project="${PROJECT_ID}"
fi

echo "Binding roles/datastore.user to ${SA_EMAIL}..."
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/datastore.user" \
  --condition=None \
  --quiet

NODES=("node-gpu-a100-1" "node-gpu-t4-1" "node-cpu-highmem-1")

for NODE in "${NODES[@]}"; do
  echo "Provisioning GCE VM: ${NODE}..."
  
  # Delete existing VM if it exists to ensure clean state
  if gcloud compute instances describe "${NODE}" --zone="${ZONE}" --project="${PROJECT_ID}" &>/dev/null; then
    echo "  Instance ${NODE} exists. Deleting prior instance for clean state..."
    gcloud compute instances delete "${NODE}" --zone="${ZONE}" --project="${PROJECT_ID}" --quiet
  fi

  gcloud compute instances create "${NODE}" \
      --project="${PROJECT_ID}" \
      --zone="${ZONE}" \
      --machine-type="e2-standard-2" \
      --service-account="${SA_EMAIL}" \
      --scopes=cloud-platform \
      --metadata=NODE_ID="${NODE}",startup-script='#!/bin/bash
        apt-get update && apt-get install -y python3-pip python3-psutil
        pip3 install google-cloud-firestore psutil
        cat << "EOF" > /opt/daemon.py
import os, time, signal, multiprocessing, psutil
from google.cloud import firestore

db = firestore.Client()
NODE_ID = os.popen("curl -s http://metadata.google.internal/computeMetadata/v1/instance/attributes/NODE_ID -H \"Metadata-Flavor: Google\"").read().strip()
active_workers = {}

def consume_resources(ram_gb, cpu_cores, duration_sec):
    chunk = bytearray(int(ram_gb * 1024 * 1024 * 1024))
    end = time.time() + duration_sec
    while time.time() < end:
        _ = [i**2 for i in range(5000)]

def listen_and_heartbeat():
    while True:
        mem = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=1)
        
        # 1. Update live system metrics to Firestore
        db.collection("resources").document(NODE_ID).set({
            "node_id": NODE_ID,
            "allocated_cpu": round((cpu_pct / 100.0) * psutil.cpu_count(), 1),
            "cpu_util_pct": cpu_pct,
            "vram_allocated_gb": round(mem.used / (1024**3), 1),
            "vram_capacity_gb": 80 if "a100" in NODE_ID else (16 if "t4" in NODE_ID else 256),
            "ram_used_gb": round(mem.used / (1024**3), 1),
            "ram_capacity_gb": round(mem.total / (1024**3), 1),
            "status": "SPIKE" if cpu_pct > 90.0 else "BUSY" if mem.percent > 40 else "IDLE",
            "last_heartbeat": firestore.SERVER_TIMESTAMP
        }, merge=True)
        
        # 2. Check for assigned jobs or termination signals
        node_doc = db.collection("resources").document(NODE_ID).get().to_dict() or {}
        active_job_id = node_doc.get("active_job_id")
        
        if active_job_id and active_job_id not in active_workers:
            job_doc = db.collection("jobs").document(active_job_id).get().to_dict() or {}
            ram_req = job_doc.get("required_ram_gb", 1.5)
            p = multiprocessing.Process(target=consume_resources, args=(ram_req, 2, 3600))
            p.start()
            active_workers[active_job_id] = p
            
        # 3. Handle Preemption/Kill signals
        for job_id, proc in list(active_workers.items()):
            if job_id != active_job_id:
                proc.terminate()
                proc.join()
                del active_workers[job_id]

        time.sleep(2)

if __name__ == "__main__":
    listen_and_heartbeat()
EOF
        python3 /opt/daemon.py > /var/log/daemon.log 2>&1 &
      '
done

echo "==============================================================================="
echo " ✅ Successfully provisioned 3 GCE demo nodes with live psutil telemetry daemons!"
echo "==============================================================================="
