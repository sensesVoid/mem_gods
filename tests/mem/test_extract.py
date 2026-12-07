"""Task 8: turn text becomes validated facts, or nothing at all."""

from mem_gods.extract import _render_prompt, build_tool_schema, extract
from mem_gods.transcript import Turn


def test_parses_tool_calls_into_facts(stub_model):
    facts = extract([Turn("user", "we moved the deploy target to fly.io", 0)], stub_model)
    assert facts[0].statement == "deploy target is fly.io"
    assert facts[0].predicate == "deploy_target"


def test_empty_tool_list_yields_no_facts(stub_model_refusing):
    assert extract([Turn("user", "hello", 0)], stub_model_refusing) == []


def test_malformed_arguments_are_dropped(stub_model_bad_args):
    assert extract([Turn("user", "x", 0)], stub_model_bad_args) == []


def test_schema_declares_every_fact_field():
    props = build_tool_schema()["parameters"]["properties"]["facts"]["items"]["properties"]
    assert set(props) >= {"statement", "subject", "predicate", "object",
                          "confidence", "contradicts"}


def test_the_prompt_is_the_excerpt_and_nothing_else():
    """An instruction ahead of the excerpt makes Needle return an empty object."""
    prompt = _render_prompt([Turn("user", "we use fly.io", 0),
                             Turn("assistant", "noted", 1)])
    assert prompt == "user: we use fly.io\nassistant: noted"
