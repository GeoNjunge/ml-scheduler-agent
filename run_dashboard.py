#!/usr/bin/env python3
"""Launch the Autonomous ML Workload Scheduler Observability Dashboard."""

import sys
from pathlib import Path

# Add src directory to PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent / "src"))

from scheduler.dashboard.server import main

if __name__ == "__main__":
    main()
