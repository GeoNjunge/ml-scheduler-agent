# 4-Minute Hackathon Demo Video Script

**Project Title:** Autonomous ML Workload Scheduler — Agentic Infrastructure Orchestration via Gemini & GCP  
**Target Category:** Best Multimodal UX ($5,000 Cash + $1,000 GCP Credits)  
**Total Duration:** 4:00 minutes  

---

## Video Timeline & Script Breakdown

| Time Window | Segment | On-Screen Action & Visual Stream | Spoken Voiceover / Narrative |
| :--- | :--- | :--- | :--- |
| **0:00 – 0:45** | **The Problem & Cluster Overview** | • Open browser to Dashboard UI (`http://localhost:8000` or Cloud Run URL).<br>• Point mouse to **Stream 1 (Physical Cluster Telemetry)** and **Stream 2 (Workload Queue)**.<br>• Show `node-gpu-a100-1` running at 100% capacity with a low-priority batch embedding workload (`job-batch-embed-001`). | *"Welcome to the Autonomous ML Workload Scheduler. Managing GPU infrastructure for modern AI workloads is a major operational challenge. High-value clusters frequently sit saturated running low-priority batch jobs, leaving no room when critical fine-tuning runs arrive with strict deadlines.<br><br>Traditional schedulers rely on rigid static rules or manual SRE intervention. Today, we're demonstrating an autonomous agent built with the Google Agent Development Kit and Gemini 2.0 that actively monitors telemetry, reasons about SLA urgency, and orchestrates zero-downtime preemption on Google Cloud Platform."* |
| **0:45 – 1:45** | **Live Trigger: Critical LLM Workload Arrival** | • Point to top **Scenario Control Bar**.<br>• Click the **"🚀 Submit Critical LLM Job"** button.<br>• Instantly switch focus to **Stream 3 (Live Agent Reasoning Chronicle)**.<br>• Watch the 7-stage visual pipeline animate in real time:<br>&nbsp;&nbsp;1. `[EVENT_RECEIVED]`<br>&nbsp;&nbsp;2. `[AGENT_WAKEUP]`<br>&nbsp;&nbsp;3. `[INSPECTING_CLUSTER]`<br>&nbsp;&nbsp;4. `[GEMINI_REASONING]`<br>&nbsp;&nbsp;5. `[WORKFLOW_TRIGGERED]`<br>&nbsp;&nbsp;6. `[ACTION_EXECUTED]`<br>&nbsp;&nbsp;7. `[STATE_VERIFIED]` | *"Let's trigger a real-world scenario by submitting an urgent Llama 3 fine-tuning workload with a tight 60-minute SLA.<br><br>Notice how our live Multimodal Chronicle springs to life across seven distinct operational stages. First, the workload event enters our asynchronous Cloud Pub/Sub pipeline. The agent wakes up and calls typed ADK tools to inspect available node capacity and current job deadlines.<br><br>Here, Gemini evaluates the cluster state: the A100 node is busy with a low-priority batch job, but our new job has CRITICAL priority and approaching deadline urgency. Gemini formulates a preemption strategy to safely pause the batch job and allocate the A100 GPU to our critical LLM run."* |
| **1:45 – 2:45** | **Autonomous Orchestration & VM Execution** | • Point to **Stream 2 (Workload Queue)** and **Stream 1 (Hardware Nodes)**.<br>• Show `job-batch-embed-001` transitioning to `PAUSED` (orange chip) and the critical LLM job transitioning to `RUNNING` (green chip with pulsing red CRITICAL badge).<br>• Show `node-gpu-a100-1` updating its assigned workload ID in real time.<br>• Expand stage 5 `[WORKFLOW_TRIGGERED]` card to reveal the Cloud Workflows execution trace. | *"Crucially, our LLM never directly executes shell commands or mutates state. Instead, it dispatches a declarative Google Cloud Workflow. The workflow executes an ordered 7-step pipeline: validating parameter safety, pausing the batch job on our Compute Engine VM daemon, releasing resources, starting the critical workload, and verifying mathematical invariants.<br><br>As you can see in our Workload Queue, the batch embedding job is safely paused with its progress preserved, and our critical fine-tuning run is immediately allocated the A100 GPU. The Deterministic Scheduler control plane validates that zero capacity invariants are violated."* |
| **2:45 – 3:30** | **Multimodal UX & Immutable Audit Trail** | • Point to **Stream 4 (Decision Audit & Correlation Inspector)**.<br>• Click on the latest decision card to view the before/after state diff and full reasoning rationale.<br>• Highlight the **Correlation ID Search Bar**.<br>• Show real-time loss curves and telemetry gauges in **Stream 1**. | *"Let's look at Stream 4—our Decision Audit & Correlation Inspector, designed for the Best Multimodal UX award category.<br><br>Every single autonomous action is persisted to Google Cloud Firestore with an immutable decision record, linked by an end-to-end correlation ID. Operators can inspect Gemini's exact reasoning summary, review before/after cluster state snapshots, and verify tool execution results with zero credential leakage.<br><br>All four visual streams—hardware telemetry, workload queues, live cognitive chronicles, and audit logs—are perfectly synchronized via Server-Sent Events with sub-second latency."* |
| **3:30 – 4:00** | **Production GCP Topology & Wrap-Up** | • Show terminal with `pytest -v` output displaying **99 passed** tests.<br>• Briefly show `Dockerfile`, `scripts/deploy.sh`, and `terraform/main.tf` files.<br>• Return to dashboard showing clean cluster state. | *"Under the hood, the entire architecture is production-ready for Google Cloud Platform. It runs as an optimized multi-stage container on Cloud Run with a least-privilege IAM service account, Cloud Pub/Sub, Firestore Native, Cloud Workflows, and Compute Engine VM adapters.<br><br>Our test suite features 99 unit, integration, and end-to-end tests passing with 100% reliability.<br><br>The Autonomous ML Workload Scheduler brings the power of agentic AI and Google Cloud to infrastructure management. Thank you!"* |

---

## Presenter Checklist & Recording Setup

1. **Terminal Setup:**
   - Window 1: Running dashboard server (`.venv/bin/python run_dashboard.py` or Cloud Run URL).
   - Window 2: Ready to execute `.venv/bin/pytest -v`.
2. **Browser Setup:**
   - Open Chrome to `http://localhost:8000` in dark mode at 100% zoom.
   - Ensure demo scenario buttons are visible and responsive.
3. **Audio / Video Quality:**
   - 1080p 60fps recording resolution.
   - Clear voiceover audio with crisp visual zooming during key chronicle animations.
