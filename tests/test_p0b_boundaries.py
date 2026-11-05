"""P0-B boundary/negative tests. No model, HTTP or tool execution."""

import json
from dataclasses import FrozenInstanceError, asdict

import pytest

from nano_gym.contracts import ToolCall, ModelDecision


def tool(call_id: str = "t1", name: str = "reserve_order", arguments: str = "{}") -> ToolCall:
    return ToolCall(tool_call_id=call_id, tool_name=name, arguments_json=arguments)


def test_p0b_multiple_calls_allowed_and_order_preserved():
    first = tool("t1", "reserve_order")
    second = tool("t2", "ship_order")
    decision = ModelDecision(model_call_id="m1", tool_calls=(first, second))
    assert [call.tool_call_id for call in decision.tool_calls] == ["t1", "t2"]
    assert [call.tool_name for call in decision.tool_calls] == ["reserve_order", "ship_order"]
    assert decision.final_text is None


@pytest.mark.parametrize("raw_arguments", [
    '{"order_id":',      # truncated JSON: E8.3-style parser failure
    "",                  # no argument bytes at all
    "not JSON",          # arbitrary raw model output
    '[1, 2]',            # valid JSON, wrong type for a future tool schema
])
def test_p0b_preserves_raw_arguments_without_parsing(raw_arguments):
    call = tool(arguments=raw_arguments)
    decision = ModelDecision(model_call_id="m1", tool_calls=(call,))
    assert decision.tool_calls[0].arguments_json == raw_arguments
    assert asdict(decision)["tool_calls"][0]["arguments_json"] == raw_arguments


@pytest.mark.parametrize("bad", ["", "   ", None, 13, True])
def test_p0b_model_call_id_must_be_nonblank_string(bad):
    with pytest.raises(ValueError, match="model_call_id"):
        ModelDecision(model_call_id=bad, final_text="done")


@pytest.mark.parametrize("field_name", ["tool_call_id", "tool_name"])
@pytest.mark.parametrize("bad", ["", "  ", None, 1, False])
def test_p0b_tool_identifiers_must_be_nonblank_strings(field_name, bad):
    data = {"tool_call_id": "t1", "tool_name": "reserve_order", "arguments_json": "{}"}
    data[field_name] = bad
    with pytest.raises(ValueError, match=field_name):
        ToolCall(**data)


@pytest.mark.parametrize("bad", [None, {}, 123, ["{}"]])
def test_p0b_arguments_must_be_raw_string(bad):
    with pytest.raises(ValueError, match="arguments_json"):
        tool(arguments=bad)


@pytest.mark.parametrize("bad", [None, [tool()], tool(), "t1"])
def test_p0b_tool_calls_container_must_be_tuple(bad):
    with pytest.raises(ValueError, match="tool_calls must be a tuple"):
        ModelDecision(model_call_id="m1", tool_calls=bad)


@pytest.mark.parametrize("bad", ["t1", None, 123, {"tool_call_id": "t1"}])
def test_p0b_tool_calls_must_contain_objects(bad):
    with pytest.raises(ValueError, match="ToolCall objects"):
        ModelDecision(model_call_id="m1", tool_calls=(bad,))


@pytest.mark.parametrize("bad", ["", "  ", 42, [], False])
def test_p0b_final_text_must_be_nonblank_string(bad):
    with pytest.raises(ValueError, match="final_text"):
        ModelDecision(model_call_id="m1", final_text=bad)


def test_p0b_neither_tools_nor_final_is_invalid():
    with pytest.raises(ValueError, match="Exactly one"):
        ModelDecision(model_call_id="m1")


def test_p0b_tools_and_final_together_is_invalid():
    with pytest.raises(ValueError, match="Exactly one"):
        ModelDecision(model_call_id="m1", tool_calls=(tool(),), final_text="done")


def test_p0b_duplicate_tool_ids_are_invalid_even_with_different_names():
    with pytest.raises(ValueError, match="Duplicate tool_call_id"):
        ModelDecision(model_call_id="m1", tool_calls=(tool("t1"), tool("t1", "ship_order")))


def test_p0b_different_ids_same_tool_name_are_valid():
    decision = ModelDecision(model_call_id="m1", tool_calls=(tool("t1"), tool("t2")))
    assert len(decision.tool_calls) == 2


def test_p0b_valid_final_decision_is_serializable():
    decision = ModelDecision(model_call_id="m2", final_text="done")
    assert json.loads(json.dumps(asdict(decision))) == {
        "model_call_id": "m2", "tool_calls": [], "final_text": "done"
    }


def test_p0b_decisions_do_not_mutate_after_creation():
    decision = ModelDecision(model_call_id="m1", tool_calls=(tool(),))
    with pytest.raises(FrozenInstanceError):
        decision.model_call_id = "m2"
    with pytest.raises(FrozenInstanceError):
        decision.tool_calls[0].arguments_json = "{}"
