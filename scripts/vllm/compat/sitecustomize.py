"""Backfill stdlib extensions absent from the server's minimal Python image."""

import sys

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
