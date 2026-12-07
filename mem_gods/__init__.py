"""mem_gods: push-based memory for SQAC.

SQLite is the source of truth; hypervectors are stored on the fact row;
extraction runs after the answer, never on the read path.
"""

from mem_gods.db import SCHEMA_VERSION, UnsupportedStorage, init_schema, open_db

__all__ = ["SCHEMA_VERSION", "UnsupportedStorage", "init_schema", "open_db"]
