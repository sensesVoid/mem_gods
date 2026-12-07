"""Evaluate fact extraction quality.

Run: python scripts/eval_extraction.py [--json out.json] [--real]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mem_gods.extraction_eval import main

if __name__ == "__main__":
    raise SystemExit(main())