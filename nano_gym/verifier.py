"""Scoring is independent of model generation and tool dispatch."""
from typing import Any, Protocol

from nano_gym.contracts import PrivateSpec, PublicTask, VerificationResult


class Verifier(Protocol):
    async def verify(
        self, public: PublicTask, private: PrivateSpec, state: object,
        trace: dict[str, Any] | None,
    ) -> VerificationResult: ...
