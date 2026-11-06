"""Check installed metadata against the pinned upstream's explicit UV exclusions."""
import argparse
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def check(pyproject: Path) -> dict:
    source = pyproject.read_bytes()
    policy = tomllib.loads(source.decode())["tool"]["uv"]
    excluded = {canonicalize_name(name) for name in policy.get("exclude-dependencies", [])}
    installed = {canonicalize_name(d.metadata["Name"]): d for d in distributions()}
    intentional, failures = [], []
    for name, dist in installed.items():
        for raw in dist.requires or []:
            req = Requirement(raw)
            if req.marker and not req.marker.evaluate():
                continue
            dependency = canonicalize_name(req.name)
            actual = installed.get(dependency)
            if actual is None:
                item = {"requiring": name, "requirement": raw}
                (intentional if dependency in excluded else failures).append(item)
            elif req.specifier and not req.specifier.contains(actual.version, prereleases=True):
                failures.append({"requiring": name, "requirement": raw, "installed": actual.version})
    return {"status": "failed" if failures else "passed_with_upstream_exclusions" if intentional else "passed",
            "pyproject_sha256": hashlib.sha256(source).hexdigest(), "declared_exclusions": sorted(excluded),
            "intentional_missing": intentional, "unexpected_problems": failures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pyproject", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = check(args.pyproject)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if report["unexpected_problems"] else 0)
