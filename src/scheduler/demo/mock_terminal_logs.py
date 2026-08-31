"""Simulated Compute Device Terminal Logs Engine for Deterministic Video Demos."""

from datetime import datetime, timezone
from typing import Dict, List, Optional


class MockTerminalLogsEngine:
    """Provides realistic, deterministic terminal stdout/stderr logs for compute nodes."""

    def __init__(self) -> None:
        self._is_preempted: bool = False
        self._custom_logs: Dict[str, List[str]] = {}

    def set_preemption_state(self, is_preempted: bool) -> None:
        """Update preemption state flag to dynamically evolve node-gpu-a100-1 logs."""
        self._is_preempted = is_preempted

    def reset(self) -> None:
        """Reset terminal logs back to initial Step 0 baseline."""
        self._is_preempted = False
        self._custom_logs.clear()

    def get_logs_for_node(self, node_id: str, limit: Optional[int] = None) -> List[str]:
        """Retrieve formatted terminal logs for a specified node identifier."""
        if node_id in self._custom_logs:
            logs = self._custom_logs[node_id]
            return logs[-limit:] if limit else logs

        if node_id == "node-gpu-a100-1":
            logs = self._get_a100_logs()
        elif node_id == "node-gpu-t4-1":
            logs = self._get_t4_logs()
        elif node_id == "node-cpu-highmem-1":
            logs = self._get_cpu_logs()
        else:
            logs = [
                f"[SYSTEM] Node '{node_id}' initialized.",
                f"[SYSTEM] Hardware probe completed. Status: HEALTHY.",
                f"[DAEMON] Telemetry daemon running (pid 1024). Waiting for workload allocations.",
            ]

        return logs[-limit:] if limit else logs

    def get_raw_logs_for_node(self, node_id: str, limit: Optional[int] = None) -> str:
        """Retrieve raw newline-delimited terminal logs for a specified node identifier."""
        logs = self.get_logs_for_node(node_id, limit=limit)
        return "\n".join(logs)

    def _get_a100_logs(self) -> List[str]:
        """Generate deterministic logs for NVIDIA A100 SXM4 80GB node."""
        base_logs = [
            "[2026-08-31 18:40:01.102 UTC] [NVIDIA-SMI] +-----------------------------------------------------------------------------------------+",
            "[2026-08-31 18:40:01.103 UTC] [NVIDIA-SMI] | NVIDIA-SMI 535.129.03             Driver Version: 535.129.03     CUDA Version: 12.2     |",
            "[2026-08-31 18:40:01.104 UTC] [NVIDIA-SMI] | GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |",
            "[2026-08-31 18:40:01.105 UTC] [NVIDIA-SMI] | Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |",
            "[2026-08-31 18:40:01.106 UTC] [NVIDIA-SMI] |=========================================+========================+======================|",
            "[2026-08-31 18:40:01.107 UTC] [NVIDIA-SMI] |   0  NVIDIA A100-SXM4-80GB        On   | 00000000:00:04.0   Off |                    0 |",
            "[2026-08-31 18:40:01.108 UTC] [NVIDIA-SMI] | N/A   68C    P0             285W / 400W |  81920MiB / 81920MiB   |   100%      Default  |",
            "[2026-08-31 18:40:01.109 UTC] [NVIDIA-SMI] +-----------------------------------------------------------------------------------------+",
            "[2026-08-31 18:40:02.310 UTC] [TORCH/CUDA] PyTorch 2.4.0+cu122 runtime initialized on device: cuda:0 (NVIDIA A100-SXM4-80GB)",
            "[2026-08-31 18:40:15.420 UTC] [JOB-001] Running 'job-batch-embed-001' (Batch Document Embedding) [Priority: LOW]",
            "[2026-08-31 18:40:15.530 UTC] [JOB-001] Embedding throughput: 1,250 docs/sec | VRAM utilized: 80.0 GB (100.0%) | CPU: 4/16 Cores",
            "[2026-08-31 18:40:30.120 UTC] [JOB-001] Process active (PID 4821) | Progress: 12.5% | Status: RUNNING",
        ]

        if not self._is_preempted:
            return base_logs

        # Appended logs after preemption trigger
        preemption_logs = [
            "[2026-08-31 18:42:14.015 UTC] [CONTROL-PLANE] SRE Scheduling Event Received: Critical job 'job-llm-finetune-003' submitted.",
            "[2026-08-31 18:42:14.080 UTC] [PREEMPTION] Safety Authority invoked preemption protocol for node-gpu-a100-1.",
            "[2026-08-31 18:42:14.105 UTC] [KERNEL/SIGNAL] SIGTSTP received for PID 4821 (job-batch-embed-001). Checkpointing memory tensors...",
            "[2026-08-31 18:42:14.340 UTC] [CHECKPOINT] Checkpoint state committed to gs://checkpoints/job-batch-embed-001/step_120.pt (Reclaimed 80.0 GB VRAM). Process suspended.",
            "[2026-08-31 18:42:14.410 UTC] [KERNEL/SIGNAL] SIGCONT dispatched for PID 5102 (job-llm-finetune-003). VRAM allocated: 80.0 GB.",
            "[2026-08-31 18:42:14.550 UTC] [CUDA/INIT] Allocating 80.0 GB VRAM for LoRA fine-tuning rank=16 alpha=32 target_modules=[q_proj, v_proj]",
            "[2026-08-31 18:42:15.100 UTC] [TRAIN/LORA] Epoch 1/20 | Step 45/500 | Loss: 2.1055 | Learning Rate: 5.00e-05",
            "[2026-08-31 18:42:16.200 UTC] [TRAIN/LORA] Throughput: 2,438 tokens/sec | GPU Util: 100% | VRAM: 80.0 / 80.0 GB",
            "[2026-08-31 18:42:17.300 UTC] [TRAIN/LORA] Epoch 1/20 | Step 46/500 | Loss: 2.0984 | Throughput: 2,438 tokens/sec | Loss: 2.1055 -> 2.0984",
        ]
        return base_logs + preemption_logs

    def _get_t4_logs(self) -> List[str]:
        """Generate deterministic logs for NVIDIA Tesla T4 16GB node."""
        return [
            "[2026-08-31 18:40:00.812 UTC] [NVIDIA-SMI] +-----------------------------------------------------------------------------------------+",
            "[2026-08-31 18:40:00.813 UTC] [NVIDIA-SMI] | NVIDIA-SMI 535.129.03             Driver Version: 535.129.03     CUDA Version: 12.2     |",
            "[2026-08-31 18:40:00.814 UTC] [NVIDIA-SMI] | GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |",
            "[2026-08-31 18:40:00.815 UTC] [NVIDIA-SMI] | Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |",
            "[2026-08-31 18:40:00.816 UTC] [NVIDIA-SMI] |=========================================+========================+======================|",
            "[2026-08-31 18:40:00.817 UTC] [NVIDIA-SMI] |   0  Tesla T4                     On   | 00000000:00:05.0   Off |                    0 |",
            "[2026-08-31 18:40:00.818 UTC] [NVIDIA-SMI] | N/A   54C    P0              52W /  70W |  16384MiB / 16384MiB   |   100%      Default  |",
            "[2026-08-31 18:40:00.819 UTC] [NVIDIA-SMI] +-----------------------------------------------------------------------------------------+",
            "[2026-08-31 18:40:02.100 UTC] [TORCH/DDP] Initialized PyTorch ResNet50 training pipeline on Tesla T4 (cuda:0)",
            "[2026-08-31 18:40:10.500 UTC] [JOB-002] Running 'job-vision-train-002' (ResNet50 Training) [Priority: HIGH]",
            "[2026-08-31 18:41:00.000 UTC] [TRAIN/VISION] Epoch 4/20 | Step 120/1000 | Loss: 1.4820 | Top-1 Acc: 78.4%",
            "[2026-08-31 18:42:10.000 UTC] [TRAIN/VISION] Image Throughput: 338 imgs/sec | GPU Temp: 54°C | Power: 52W",
            "[2026-08-31 18:42:14.000 UTC] [TRAIN/VISION] Epoch 4/20 | Step 125/1000 | Loss: 1.4795 | Image Throughput: 338 imgs/sec",
        ]

    def _get_cpu_logs(self) -> List[str]:
        """Generate deterministic logs for High-Memory CPU compute node."""
        return [
            "[2026-08-31 18:40:00.001 UTC] [KERNEL] Linux compute-highmem-1 6.1.0-21-cloud-amd64 #1 SMP PREEMPT_DYNAMIC Debian",
            "[2026-08-31 18:40:00.005 UTC] [SYSTEMD] Systemd 252.22-1~deb12u1 booted. 32 CPU Cores, 256.0 GB System RAM detected.",
            "[2026-08-31 18:40:00.020 UTC] [ACCEL] No discrete GPU accelerators detected on PCI bus (CPU_HIGHMEM profile).",
            "[2026-08-31 18:41:00.000 UTC] [TELEMETRY] Memory Telemetry: 0.0 GB / 256.0 GB RAM allocated (0 / 256 GB RAM in use).",
            "[2026-08-31 18:42:00.000 UTC] [KERNEL] CPU Governor: powersave | Core load: 0.0% (32 Cores Idle) | Status: IDLE",
            "[2026-08-31 18:42:14.000 UTC] [DAEMON] Waiting for CPU-bound batch or data preprocessing workload allocations.",
        ]


# Global singleton instance
mock_terminal_logs = MockTerminalLogsEngine()
