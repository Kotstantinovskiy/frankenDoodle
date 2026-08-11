#!/usr/bin/env python3
"""Run the vLLM CLI on minimal Python builds without stdlib ``_lzma``."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Model inspection and engine workers are fresh Python subprocesses. Point
# them at the same startup shims before importing vLLM.
compat = str(Path(__file__).with_name("vllm_compat"))
os.environ["PYTHONPATH"] = compat + os.pathsep + os.environ.get("PYTHONPATH", "")

try:
    import lzma  # noqa: F401
except ImportError:
    from backports import lzma

    sys.modules["lzma"] = lzma

try:
    import sqlite3  # noqa: F401
except ImportError:
    import pysqlite3

    sys.modules["sqlite3"] = pysqlite3
    sys.modules["sqlite3.dbapi2"] = pysqlite3.dbapi2

from vllm.entrypoints.cli.main import main


if __name__ == "__main__":
    main()
