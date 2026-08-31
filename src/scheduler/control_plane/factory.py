"""Factory module for creating cluster backend instances."""

from __future__ import annotations

import os
from typing import Any, Optional, Union

from .backend import ClusterBackend
from ..compute_engine.compute_engine_adapter import ComputeEngineAdapter
from ..simulator.simulator import ClusterSimulator


def get_backend(
    backend_type: Optional[str] = None,
    base_url: Optional[str] = None,
    auth_token: Optional[str] = None,
    app: Optional[Any] = None,
    **kwargs: Any,
) -> ClusterBackend:
    """Instantiate and return the configured compute cluster backend.

    Supports:
    - "simulator" / "sim" -> ClusterSimulator (local deterministic simulator)
    - "gcp_vm" / "compute_engine" / "vm" -> ComputeEngineAdapter (Compute Engine VM REST adapter)

    Defaults to reading environment variable `WORKLOAD_BACKEND` ("registry" by default).
    """
    selected = backend_type or os.getenv("WORKLOAD_BACKEND", "registry")
    selected_norm = selected.strip().lower()


    seed_demo = kwargs.pop("seed_demo", False)

    if selected_norm in ("simulator", "sim", "local"):
        if seed_demo:
            from ..demo.demo_data import create_demo_cluster
            return create_demo_cluster(**kwargs)
        return ClusterSimulator(**kwargs)

    elif selected_norm in ("gcp_vm", "compute_engine", "vm", "remote"):
        vm_url = base_url or os.getenv("COMPUTE_ENGINE_VM_URL", "http://127.0.0.1:8080")
        vm_token = auth_token or os.getenv("COMPUTE_ENGINE_VM_TOKEN")
        return ComputeEngineAdapter(
            base_url=vm_url,
            auth_token=vm_token,
            app=app,
            **kwargs,
        )

    elif selected_norm in ("registry", "dynamic", "hybrid", "compute_registry"):
        vm_url = base_url or kwargs.pop("gcp_base_url", None) or os.getenv("COMPUTE_ENGINE_VM_URL", "http://127.0.0.1:8080")
        vm_token = auth_token or kwargs.pop("gcp_auth_token", None) or os.getenv("COMPUTE_ENGINE_VM_TOKEN")
        from ..compute_engine.adapters.gcp import GCPComputeAdapter
        from ..compute_engine.adapters.simulated import SimulatedComputeAdapter
        from ..compute_engine.registry import ComputeRegistry

        sim_adapter = kwargs.pop("simulated_adapter", None) or SimulatedComputeAdapter()
        gcp_adapter = kwargs.pop("gcp_adapter", None) or GCPComputeAdapter(base_url=vm_url, auth_token=vm_token, app=app)
        
        if seed_demo:
            from ..demo.demo_data import create_demo_compute_registry
            reg = create_demo_compute_registry()
            reg.simulated_adapter = sim_adapter
            reg.gcp_adapter = gcp_adapter
            return reg

        return ComputeRegistry(
            simulated_adapter=sim_adapter,
            gcp_adapter=gcp_adapter,
            **kwargs,
        )



    raise ValueError(
        f"Unknown backend type '{selected}'. Supported backends: 'simulator', 'gcp_vm', 'registry'."
    )


