"""Run: python examples/p0b_demo.py"""

from nano_gym.contracts import ModelDecision, ToolCall


# Two actions requested in model-output order. Nothing is executed.
decision = ModelDecision(
    model_call_id="m1",
    tool_calls=(
        ToolCall("t1", "reserve_order", '{"order_id":"O-101"}'),
        ToolCall("t2", "ship_order", '{"order_id":"O-101"}'),
    ),
)
print("TOOLS REQUESTED:", [call.tool_name for call in decision.tool_calls])
print("FINAL ANSWER:", decision.final_text)

# A malformed argument string is *allowed* at the model-output boundary.
malformed = ModelDecision(
    model_call_id="m2",
    tool_calls=(ToolCall("t3", "reserve_order", '{"order_id":'),),
)
print("RAW INVALID JSON PRESERVED:", repr(malformed.tool_calls[0].arguments_json))

# Identity collision is a contract violation.
try:
    ModelDecision(
        model_call_id="m3",
        tool_calls=(ToolCall("t1", "reserve_order", "{}"), ToolCall("t1", "ship_order", "{}")),
    )
except ValueError as exc:
    print("EXPECTED DUPLICATE ERROR:", exc)
