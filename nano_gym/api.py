"""Small public entry points; capture observes the Verifier input before Close."""
from copy import deepcopy
from dataclasses import asdict
import json

from nano_gym.authority import AUTHORITY_CODECS
from nano_gym.engine import EpisodeRunner
from nano_gym.model import ScriptedModel
from nano_gym.storage import (
    ScriptSpec, StoredEpisode, VerificationSnapshot, current_provenance,
    dumps_episode, loads_episode,
)


async def run(task, agent, environment, verifier, **limits):
    """Return EpisodeRecord. The Verifier remains an explicit dependency."""
    return await EpisodeRunner(environment, verifier, **limits).run(task, agent)


class SnapshotVerifier:
    def __init__(self, verifier):
        self.verifier = verifier
        self.snapshot = VerificationSnapshot("not_reached")

    async def verify(self, public, private, state, trace=None):
        try:
            codec_key = next(
                (key for key, codec in AUTHORITY_CODECS.items() if type(state) is codec.world_type), None,
            )
            if codec_key is None:
                raise ValueError("no snapshot codec for this state type")
            data = AUTHORITY_CODECS[codec_key].dump(state)
            self.snapshot = VerificationSnapshot(
                "available", codec_key, data, deepcopy(trace),
                verifier_id=AUTHORITY_CODECS[codec_key].identify_verifier(self.verifier),
            )
        except Exception as exc:
            self.snapshot = VerificationSnapshot("unavailable", trace=deepcopy(trace),
                                                 reason=f"{type(exc).__name__}: {exc}")
        return await self.verifier.verify(public, private, state, trace)


LIVE_MODEL_SCRIPT = ScriptSpec("__live_model__", "live", ())


async def capture(task, script: ScriptSpec, environment, verifier, *, code_revision=None, **limits) -> StoredEpisode:
    """Run a finite script and capture a detached, serializable audit envelope.

    Cancellation and critical Journal errors propagate; they produce no complete
    StoredEpisode. Nothing writes a file until append_jsonl is called explicitly.
    """
    provenance = current_provenance(code_revision)
    # Freeze the declared input before running so saved scripts/tasks cannot drift.
    task, script = deepcopy(task), deepcopy(script)
    observer = SnapshotVerifier(verifier)
    result = await EpisodeRunner(environment, observer, **limits).run_detailed(deepcopy(task), ScriptedModel(script.steps))
    stored = StoredEpisode(task, script, provenance, result.record, result.journal, observer.snapshot)
    return loads_episode(dumps_episode(stored))


async def capture_model(task, model, environment, verifier, *, code_revision=None, **limits) -> StoredEpisode:
    """Run any ModelAdapter (including OpenAI/vLLM HTTP) and capture an auditable envelope."""
    provenance = current_provenance(code_revision)
    frozen_task = deepcopy(task)
    observer = SnapshotVerifier(verifier)
    result = await EpisodeRunner(environment, observer, **limits).run_detailed(deepcopy(frozen_task), model)
    stored = StoredEpisode(frozen_task, LIVE_MODEL_SCRIPT, provenance, result.record, result.journal, observer.snapshot)
    return loads_episode(dumps_episode(stored))
