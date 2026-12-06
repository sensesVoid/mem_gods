"""Cactus Needle 3 as the ``Stop`` extractor.

Needle has two faces. ``complete()`` is tool calling: the model picks a
function and fills its arguments. ``extract(text, schema)`` is structured
extraction: declare a shape, hand over text, get one typed object back — or
``None`` when the text holds nothing worth recording.

Extraction is the one that works here. Measured against this schema, tool
calling refused outright (empty ``function_calls``, confidence 0.003) unless
a trigger regex forced a call, and the forced call came back with an empty
``object``, which ``_validate`` correctly throws away. ``extract`` returns an
object the validator accepts.

Two limits follow from that choice, and both are deliberate:

* ``strict=True`` — the default — rejects any value not literally grounded in
  the input, so it always fails on ``confidence``, a number the text does not
  contain. Extraction therefore runs ``strict=False``, and the result still
  passes through ``mem_gods.extract._validate`` like any other model output.
* ``extract`` returns one object per call, but that object may carry a
  ``facts`` array, so one ``Stop`` can write every durable fact it holds.
  ``Extractor`` already allows a list; Needle now fills every seat of it.

The engine is imported on the first extraction, never at import time, so the
read path does not pay for it and a machine without the extra still runs.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

DEFAULT_MAX_NEW_TOKENS = 512


def _load_extract() -> Callable[..., Any]:
    """Import the engine and hand back ``cactus.extract``."""
    # The hook runs unattended and stores personal facts, so the vendor's
    # usage ping is opt-in here rather than opt-out. An explicit setting wins.
    os.environ.setdefault("CACTUS_TELEMETRY", "0")
    import cactus

    return cactus.extract


class NeedleExtractor:
    """Adapts Needle's extraction surface to the ``Extractor`` protocol."""

    def __init__(
        self,
        extract: Callable[..., Any] | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ):
        self._extract = extract
        self._max_new_tokens = max_new_tokens

    def call(self, tools: dict, prompt: str) -> list[dict]:
        """The object Needle filled, as one call; empty when it refused."""
        schema = next(iter(tools.values()), None)
        if not isinstance(schema, dict):
            return []

        if self._extract is None:
            self._extract = _load_extract()

        result = self._extract(
            prompt, schema, max_new_tokens=self._max_new_tokens, strict=False
        )
        if not isinstance(result, dict) or not result:
            return []

        name = schema.get("name", "")
        # Needle fills one object; that object may carry every fact in an
        # array (commonly `facts`), or the engine/test may hand back a list
        # directly. Expand any of those into one call per fact.
        if isinstance(result, list):
            return [
                {"name": name, "arguments": item}
                for item in result if isinstance(item, dict) and item
            ]
        if isinstance(result, dict):
            for key in ("facts", "items", "records", "memories", "entries"):
                value = result.get(key)
                if isinstance(value, list):
                    calls = [
                        {"name": name, "arguments": item}
                        for item in value if isinstance(item, dict) and item
                    ]
                    if calls:
                        return calls
            return [{"name": name, "arguments": result}]
        return []
