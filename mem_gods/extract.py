"""Schema-constrained fact extraction.

The model fills one tool schema and is free to return nothing. Arguments are
validated here rather than trusted, because a hallucinated shape must not reach
the fact table, and an empty list is a legitimate answer the system respects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from mem_gods.transcript import Turn

TOOL_NAME = "remember_fact"
MAX_PROMPT_CHARS = 12_000

FACT_PROPERTIES = {
    "statement": {
        "type": "string",
        "description": "One self-contained sentence stating the fact.",
    },
    "subject": {"type": "string", "description": "What the fact is about."},
    "predicate": {
        "type": "string",
        "description": "Snake_case relation, e.g. deploy_target.",
    },
    "object": {"type": "string", "description": "The value or target."},
    "confidence": {
        "type": "number",
        "description": "0 to 1: how sure the text states this outright.",
    },
    "contradicts": {
        "type": "integer",
        "description": "Existing fact id this one conflicts with, if known.",
    },
}


@dataclass(frozen=True)
class ExtractedFact:
    statement: str
    subject: str
    predicate: str
    object: str
    confidence: float
    contradicts: int | None = None


class Extractor(Protocol):
    def call(self, tools: dict, prompt: str) -> list[dict]:
        """Ask the model to call a tool; return the calls it made."""


def build_tool_schema() -> dict:
    fact_schema = {
        "type": "object",
        "properties": dict(FACT_PROPERTIES),
        "required": ["statement", "subject", "predicate", "object", "confidence"],
    }
    return {
        "name": TOOL_NAME,
        "description": (
            "Record every durable fact worth remembering across sessions. "
            "Record only what the text states, never what you infer. Put one "
            "object in `facts` for each fact; use an empty list when the text "
            "contains no durable fact."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                # Kept at the top level for callers that still submit a single
                # fact; the preferred, multi-fact shape is the `facts` array.
                **FACT_PROPERTIES,
                "facts": {
                    "type": "array",
                    "items": fact_schema,
                    "description": "Every durable fact stated in the text.",
                },
            },
            "required": ["facts"],
        },
    }


def _render_prompt(turns: list[Turn]) -> str:
    """The excerpt as plain text, with no instruction in front of it.

    The instruction lives in :func:`build_tool_schema`, because that is what
    extraction models read. A meta-instruction ahead of the excerpt makes
    Needle return an empty ``object``, which ``_validate`` then drops.
    """
    body = "\n".join(f"{turn.role}: {turn.text}" for turn in turns)
    return body[:MAX_PROMPT_CHARS]


def _as_sentence(statement: str, subject: str, predicate: str, obj: str) -> str:
    """Return a self-contained sentence, synthesising one if needed.

    The extractor model often emits a bare token (e.g. ``fly.io``) in the
    ``statement`` field. When that happens, prefer a predicate that already
    reads as a phrase, otherwise build ``"<subject> is <object>"``.
    """
    statement = statement.strip()
    # A real phrase from the model is already a usable sentence fragment;
    # only a bare token needs to be rebuilt. Keep punctuation as the model
    # wrote it so stored facts stay consistent with hand-written ones.
    if " " in statement:
        return statement
    predicate = predicate.strip()
    if " " in predicate:
        return predicate if predicate.endswith((".", "!", "?")) else predicate + "."
    # `statement` is the most reliable field (the key value); subject/object
    # are often noisy or hallucinated, so build the sentence from those two.
    subject_clean = subject.strip().replace("_", " ").lower()
    value = statement.strip()
    if subject_clean and value:
        return f"{subject_clean} is {value}"
    return statement


def _validate(arguments: dict) -> ExtractedFact:
    statement = arguments["statement"]
    subject = arguments["subject"]
    predicate = arguments["predicate"]
    obj = arguments["object"]
    confidence = arguments["confidence"]

    for name, value in (
        ("statement", statement), ("subject", subject),
        ("predicate", predicate), ("object", obj),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")

    # The extractor's small model emits noisy identifiers (e.g. "Deploy_target"
    # or "deploy target" for the same thing). Normalise them so the stored
    # triple is stable and queryable: subject as lower-case words, predicate as
    # snake_case, object trimmed of stray whitespace.
    subject = " ".join(subject.strip().replace("_", " ").split()).lower()
    predicate = "_".join(predicate.strip().lower().split())
    obj = " ".join(obj.strip().split())
    if not subject or not predicate or not obj:
        raise ValueError("subject, predicate and object must not be empty")

    # The extractor's small model tends to put a bare value in `statement`.
    # Rebuild it as a sentence when it is not already one, so recall and the
    # vector index see a self-contained fact rather than a lone token.
    statement = _as_sentence(statement, subject, predicate, obj)

    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be a number")
    if not 0.0 <= float(confidence) <= 1.0:
        raise ValueError("confidence must be between 0 and 1")

    contradicts = arguments.get("contradicts")
    if contradicts is not None:
        if isinstance(contradicts, bool) or not isinstance(contradicts, int):
            raise ValueError("contradicts must be an integer fact id")

    return ExtractedFact(
        statement=statement.strip(),
        subject=subject.strip(),
        predicate=predicate.strip(),
        object=obj.strip(),
        confidence=float(confidence),
        contradicts=contradicts,
    )


def extract(turns: list[Turn], model: Extractor) -> list[ExtractedFact]:
    """One model call; every returned call becomes a fact or is dropped."""
    if not turns:
        return []

    calls = model.call({TOOL_NAME: build_tool_schema()}, _render_prompt(turns)) or []

    arguments_list: list[dict] = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        arguments = call.get("arguments")
        if not isinstance(arguments, dict):
            continue
        # A single call may carry every fact in an array (commonly `facts`);
        # older callers may hand back one flat fact object or a bare list.
        if isinstance(arguments, list):
            for item in arguments:
                if isinstance(item, dict):
                    arguments_list.append(item)
            continue
        expanded = False
        for key in ("facts", "items", "records", "memories", "entries"):
            value = arguments.get(key)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        arguments_list.append(item)
                expanded = True
                break
        if not expanded:
            arguments_list.append(arguments)

    facts: list[ExtractedFact] = []
    for arguments in arguments_list:
        try:
            facts.append(_validate(arguments))
        except (KeyError, TypeError, ValueError):
            continue
    return facts
