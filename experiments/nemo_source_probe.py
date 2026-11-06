"""Execute pinned source function bodies with explicit DTO/transport test doubles.

This is NOT an installed NeMo integration or official test suite. Dependencies,
Pydantic validation, HTTP servers, capture middleware and run() coordination are
outside this probe. Supply the three original files from the pinned commit.
"""
import argparse
import ast
import asyncio
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter, time
from types import SimpleNamespace

COMMIT = "1f8afc71d45fac14872d86fe300374afa2001e7a"
SOURCES = {
    "responses_api_agents/simple_agent/app.py": "82130dc8b5e94389e23c5a8c4649a8d21f6dc001cb15553bc21aea5952b9ac99",
    "resources_servers/example_single_tool_call/app.py": "fe38ee9ea28be42ec72c011039753709efbdade6da9d253c40a7f6d46d4f6721",
    "nemo_gym/rollout_collection.py": "fa00bccfecb4840d9c9ab7df158506e125732a7b0a29f1fd413c6aa0d6ec9380",
}


class DTO(SimpleNamespace):
    """Deliberately permissive stand-in, not a NeMo schema validator."""
    def __init__(self, **data):
        super().__init__(**{**{k: [] for k in ("output", "turns", "invocations", "model_calls", "tool_calls", "gaps", "conversation")},
                            "usage": None, "incomplete_details": None, "metadata": None,
                            "invocation_id": None, "detail": None, **data})

    def model_copy(self, *, deep=False, update=None):
        data = deepcopy(vars(self)) if deep else dict(vars(self))
        return type(self)(**{**data, **(update or {})})

    def model_dump(self, **kwargs):
        def dump(value):
            if isinstance(value, DTO):
                return {k: dump(v) for k, v in vars(value).items()}
            if isinstance(value, list):
                return [dump(v) for v in value]
            return value
        return dump(self)

    @classmethod
    def model_validate(cls, data):
        def wrap(value):
            if isinstance(value, dict):
                return DTO(**{k: wrap(v) for k, v in value.items()})
            if isinstance(value, list):
                return [wrap(v) for v in value]
            return value
        return wrap(data)


def load_functions(root, path, names, namespace):
    source = (root / path).read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n") + b"\n"
    if hashlib.sha256(source).hexdigest() != SOURCES[path]:
        raise ValueError(f"source hash mismatch: {path}")
    tree = ast.parse(source, filename=path)
    nodes = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError("required source functions not found")
    # Future annotations avoid importing the framework merely to resolve hints.
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), path, "exec"), namespace)


async def scenario(namespace, raw):
    calls = []
    first = {"id": "model-1", "output": [{"type": "function_call", "name": "get_weather", "call_id": "t1", "arguments": raw}]}
    final = {"id": "model-2", "output": [{"type": "message", "role": "assistant", "content": "done"}]}

    class Client:
        async def post(self, *, server_name, **kwargs):
            calls.append(server_name)
            if server_name == "model":
                return DTO(payload=first if calls.count("model") == 1 else final, cookies={})
            return DTO(status=200, cookies={}, content=DTO(read=read_content))

    async def read_content():
        return b'{"city":"Paris","weather_description":"The weather in Paris is cold."}'

    agent = DTO(server_client=Client(), config=DTO(model_server=DTO(name="model"), resources_server=DTO(name="weather"), max_steps=4))
    response, trace, _, _ = await namespace["_create_episode"](
        agent, DTO(input=[DTO(type="message", role="user", content="get weather")]),
        model_url_path="/v1/responses", collect_trajectory=True, task_id="probe", rollout_id="r0",
    )
    body = DTO(response=response)
    # BaseVerifyResponse is also a DTO double; only verify's source body is tested.
    score = await namespace["verify"](None, body)
    row = {"task_id": "probe", "task_index": 0, "rollout_index": 0, "rollout_id": "r0"}
    top = namespace["_build_trajectory_record"](row, {"ng_trajectory": trace.model_dump()})
    nested = namespace["_build_trajectory_record"](row, {"response": {"_ng_trajectory": trace.model_dump()}})
    return {"arguments": raw, "model_posts": calls.count("model"), "resource_posts": calls.count("weather"),
            "example_intent_reward": score.reward, "executor_tools": len(trace.tool_calls),
            "executor_status": trace.tool_calls[0].status, "executor_error_type": trace.tool_calls[0].error_type,
            "canonical_tools_top_level_input": len(top.tool_calls), "canonical_tools_nested_only_input": len(nested.tool_calls),
            "nested_only_gaps": [gap.code for gap in nested.gaps]}


async def probe(root):
    async def no_status_error(response):
        return None

    async def response_json(response):
        return response.payload

    namespace = {"json": json, "time": time, "perf_counter": perf_counter, "Counter": Counter,
                 "raise_for_status": no_status_error, "get_response_json": response_json,
                 "accumulate_response_usage": lambda old, new: None, "_cookies": lambda response: {},
                 "NG_TRAJECTORY_KEY": "ng_trajectory", "TASK_INDEX_KEY_NAME": "task_index",
                 "ROLLOUT_INDEX_KEY_NAME": "rollout_index", "maybe_rollout_id_from_run_body": lambda row: row.get("rollout_id")}
    for name in ("NeMoGymResponse", "NeMoGymEasyInputMessage", "NeMoGymFunctionCallOutput", "ModelCallRef", "TrajectoryTurn",
                 "TrajectoryToolCall", "AgentInvocation", "TrajectoryRecord", "ObservationGap", "BaseVerifyResponse"):
        namespace[name] = DTO
    load_functions(root, "responses_api_agents/simple_agent/app.py", {"_create_episode"}, namespace)
    load_functions(root, "resources_servers/example_single_tool_call/app.py", {"verify"}, namespace)
    load_functions(root, "nemo_gym/rollout_collection.py", {"_build_trajectory_record", "_trajectory_identity", "_turns_from_model_calls"}, namespace)
    cases = [await scenario(namespace, raw) for raw in ('{"city":"Paris"}', "{invalid")]
    assert cases[0]["resource_posts"] == 1 and cases[0]["executor_status"] == "completed"
    assert cases[1]["resource_posts"] == 0 and cases[1]["executor_error_type"] == "JSONDecodeError"
    assert all(case["model_posts"] == 2 and case["example_intent_reward"] == 1 for case in cases)
    assert all(case["canonical_tools_top_level_input"] == 1 and case["canonical_tools_nested_only_input"] == 0 for case in cases)
    return {"kind": "isolated_source_function_probe", "upstream_commit": COMMIT, "source_sha256": SOURCES,
            "official_suite_executed": False, "framework_installed": False,
            "boundary": "Original selected function bodies; DTOs and HTTP are local doubles. No claim about full run()/server/capture paths.",
            "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(probe(args.source_root)), indent=2))
