"""Run built-in fixtures and inspect/audit strict JSONL from any directory."""
import argparse
import asyncio
from dataclasses import asdict
import json
import sys
from uuid import uuid4

from nano_gym.api import capture
from nano_gym.audit import audit_episode
from nano_gym.contracts import EpisodeKey
from nano_gym.fixtures import ENVIRONMENTS, SCENARIOS, fixture
from nano_gym.storage import StorageError, append_jsonl, read_jsonl


def _parser():
    parser = argparse.ArgumentParser(prog="nano-gym", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run a finite fixture and append one complete Episode")
    run.add_argument("--environment", choices=ENVIRONMENTS, required=True)
    run.add_argument("--scenario", choices=SCENARIOS, default="success")
    run.add_argument("--output", required=True)
    run.add_argument("--run-id", default=None)
    run.add_argument("--rollout-id", default="r0")
    run.add_argument("--attempt", type=int, default=0)
    run.add_argument("--code-revision", default=None, help="optional caller-declared Git revision; source hash is always saved")
    run.add_argument("--max-model-calls", type=int, default=8)
    run.add_argument("--max-tool-calls", type=int, default=16)
    for name in ("inspect", "audit"):
        command = commands.add_parser(name, help="read saved outcomes" if name == "inspect" else "recheck saved sources, views and scores")
        command.add_argument("path")
    return parser


async def _execute(args):
    if args.command == "run":
        key = EpisodeKey(args.run_id or f"cli-{uuid4().hex}", args.environment,
                         "O-101" if args.environment == "order" else "weather-Paris", args.rollout_id, args.attempt)
        task, script, environment, verifier = fixture(args.environment, args.scenario, key)
        episode = await capture(task, script, environment, verifier, code_revision=args.code_revision,
                                max_model_calls=args.max_model_calls, max_tool_calls=args.max_tool_calls)
        append_jsonl(args.output, episode)
        print(json.dumps({"output": args.output, "identity": asdict(key), "execution": asdict(episode.record.execution),
                          "verification": asdict(episode.record.verification) if episode.record.verification else None,
                          "health": episode.record.evidence_health["verdict"]}, allow_nan=False))
        return 0
    episodes = read_jsonl(args.path)
    if not episodes:
        raise StorageError("JSONL contains no Episodes")
    if args.command == "inspect":
        print(json.dumps({"episodes": [asdict(episode.record) for episode in episodes]}, allow_nan=False))
        return 0
    reports = [await audit_episode(episode) for episode in episodes]
    print(json.dumps({"episodes": reports}, allow_nan=False))
    return 0 if all(report["status"] == "passed" for report in reports) else 1


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        return asyncio.run(_execute(args))
    except (StorageError, OSError, ValueError) as exc:
        print(f"nano-gym: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
