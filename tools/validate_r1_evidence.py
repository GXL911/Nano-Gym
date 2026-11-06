"""Validate a downloaded R1 bundle on Windows or Linux using only stdlib."""
import argparse
import hashlib
import json
from pathlib import Path

COMMIT = "1f8afc71d45fac14872d86fe300374afa2001e7a"


def validate(root: Path) -> dict:
    def load(relative):
        return json.loads((root / relative).read_text(encoding="utf-8"))

    manifest = load("sha256.json")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != "sha256.json"}
    assert set(manifest) == actual, "hash manifest does not cover exactly the evidence files"
    for name, digest in manifest.items():
        path = (root / name).resolve()
        assert path.is_relative_to(root.resolve()), "manifest escapes bundle"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    environment, summary = load("environment.json"), load("summary.json")
    assert environment["commit"] == summary["upstream_commit"] == COMMIT
    assert hashlib.sha256((root / "upstream-sources/uv.lock").read_bytes()).hexdigest() == environment["lock_sha256"]
    assert environment["upstream_git_status"] == "", "tracked upstream source changed"
    versions = {x["name"].lower(): x["version"] for x in environment["dependencies"]}
    assert versions["nemo-gym"] == "0.7.0" and versions["openai"] == "2.44.0"
    cases = summary["cases"]
    expected = {f"r1-{route}-{scenario}" for route in ("legacy", "environment") for scenario in ("valid", "invalid", "repair")}
    assert len(cases) == 6 and {x["case"] for x in cases} == expected
    required = ("collector_row.json", "run_request.json", "run_response.json", "collector_before_capture.json", "collector_before_projection.json", "canonical_record.json")
    wire = [load(p.relative_to(root)) for p in sorted((root / "wire").glob("*.json"))]
    assert all(x["asgi_finished"] for x in wire), "wire observers did not finish"
    for case in cases:
        name, scenario = case["case"], case["scenario"]
        assert all((root / name / part).is_file() for part in required), name
        events = [x for x in wire if x["case"] == name]
        models = [x for x in events if x["server"] == "model" and x["path"].endswith("/v1/responses")]
        tools = [x for x in events if x["server"] == "resources" and x["path"].endswith("/get_weather")]
        assert len(models) == case["model_posts"] == (3 if scenario == "repair" else 2)
        assert len(tools) == case["get_weather_posts"] == (0 if scenario == "invalid" else 1)
        assert all(x["status"] == 200 and x["error"] is None for x in models + tools)
        record = load(f"{name}/canonical_record.json")
        canonical = record["ng_trajectory"]
        assert record["reward"] == case["reward"] == 1.0
        assert len(canonical["tool_calls"]) == case["canonical_tool_calls"]
        assert [x["code"] for x in canonical["gaps"]] == case["gap_codes"]
        if case["route"] == "environment":
            assert case["agent_close_receipts"] == 1
    assert len(load("health_result.json")["rollouts"]) == 6
    return {"status": "passed", "upstream_commit": COMMIT, "cases": 6, "hashed_files": len(manifest),
            "scope": "evidence completeness and frozen script controls; canonical tool count/Health verdict are observed outcomes"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate(args.root)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
