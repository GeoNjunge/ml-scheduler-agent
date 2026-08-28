#!/usr/bin/env python3
"""Root CLI shortcut for trigger_event."""

import sys
from pathlib import Path

# Add src directory to PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent / "src"))

from scheduler.cli.trigger_event import main

if __name__ == "__main__":
    main()
