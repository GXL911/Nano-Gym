"""Run with: python examples/p0c_demo.py"""

from dataclasses import asdict
import json

from nano_gym.contracts import VerificationResult

results = [
    VerificationResult(
        reward=1.0, measurement_valid=True, mask_sample=False,
        components={"state": 1.0},
    ),
    VerificationResult(
        reward=0.0, measurement_valid=True, mask_sample=False,
        components={"state": 0.0},
        failure_kind="agent_tool_argument_error",
        failure_reason="A bad tool argument did not change the final state",
    ),
    VerificationResult(
        reward=None, measurement_valid=False, mask_sample=True,
        components={"communication": 1.0},
        failure_kind="verifier_unavailable",
        failure_reason="Authoritative order state could not be read",
    ),
]

for index, result in enumerate(results, start=1):
    print(f"case {index}:", json.dumps(asdict(result), ensure_ascii=False, allow_nan=False))

usable = [r.reward for r in results if not r.mask_sample]
print(f"scored={len(usable)} masked={len(results) - len(usable)} mean_reward={sum(usable) / len(usable):.2f}")
