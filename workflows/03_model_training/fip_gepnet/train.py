#!/usr/bin/env python3
"""Normal GEPNet training entry: loss-only search, then selected training."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
from run_task import main

if __name__ == '__main__':
    main()
