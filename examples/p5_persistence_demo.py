"""Save and independently audit normal, masked, damaged and late-timeout Episodes."""
import argparse
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from nano_gym.api import SnapshotVerifier, capture
from nano_gym.audit import audit_episode
from nano_gym.contracts import EpisodeKey
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.order_fulfillment import OrderEnvironment
from nano_gym.environments.simple_tool_call import WeatherEnvironment
from nano_gym.fixtures import ENVIRONMENTS, SCENARIOS, fixture
from nano_gym.model import ScriptedModel
from nano_gym.storage import SCHEMA_VERSION, StoredEpisode, append_jsonl, current_provenance, read_jsonl
from nano_gym.trajectory import TrajectoryProjector


class BrokenVerifier:
    async def verify(self, *args):
        raise RuntimeError("injected verifier unavailable")


class BrokenClose(OrderEnvironment):
    async def close(self, key, state):
        await super().close(key, state)
        raise RuntimeError("injected close failure")


class LateReturn(WeatherEnvironment):
    async def execute(self, state, name, args):
        await super().execute(state, name, args)
        await asyncio.Event().wait()


class DropTools(TrajectoryProjector):
    def project(self, events, episode_id=None):
        result = super().project(events, episode_id)
        result["tool_calls"] = []
        return result


async def generate(path):
    labels = []
    for environment in ENVIRONMENTS:
        for scenario in SCENARIOS:
            label = f"{environment}-{scenario}"
            key = EpisodeKey("p5-demo", environment, "O-101" if environment == "order" else "weather-Paris", label)
            args = fixture(environment, scenario, key)
            append_jsonl(path, await capture(*args))
            labels.append(label)
    for label in ("verifier-error", "close-error", "late-timeout", "projection-loss", "admission-error"):
        environment = "order" if label == "close-error" else "weather"
        key = EpisodeKey("p5-demo", environment, "O-101" if environment == "order" else "weather-Paris", label)
        task, script, env, verifier = fixture(environment, "success", key)
        if label == "projection-loss":
            observer = SnapshotVerifier(verifier)
            runner = EpisodeRunner(env, observer)
            runner.projector = DropTools()
            result = await runner.run_detailed(task, ScriptedModel(script.steps))
            episode = StoredEpisode(task, script, current_provenance(), result.record, result.journal, observer.snapshot)
        else:
            if label == "verifier-error":
                verifier = BrokenVerifier()
            if label == "close-error":
                env = BrokenClose()
            if label == "late-timeout":
                env = LateReturn()
            if label == "admission-error":
                task = replace(task, environment_name="different")
            episode = await capture(task, script, env, verifier, **({"tool_timeout_s": 0.01} if label == "late-timeout" else {}))
        append_jsonl(path, episode)
        labels.append(label)
    reports = []
    for label, episode in zip(labels, read_jsonl(path), strict=True):
        report = await audit_episode(episode)
        record = episode.record
        expected = "failed" if label == "projection-loss" else "unobserved" if label == "verifier-error" else "passed"
        assert report["status"] == expected, (label, report)
        reports.append({"case": label, "reward": record.verification.reward if record.verification else None,
                        "measurement_valid": record.verification.measurement_valid if record.verification else None,
                        "execution": record.execution.status, "health": record.evidence_health["verdict"],
                        "cleanup_failures": len(record.cleanup_failures), "offline_audit": report})
    return {"format": "p5-demo-summary/1", "jsonl_schema": SCHEMA_VERSION, "cases": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        result = asyncio.run(generate(args.output or Path(directory) / "episodes.jsonl"))
        print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
