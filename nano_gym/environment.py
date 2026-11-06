"""The state and tool boundary. No model or scoring logic lives here."""
from typing import Any, Protocol

from nano_gym.contracts import EpisodeKey, PublicTask


class ToolBusinessError(Exception):
    """A tool rejected an action; the model may observe it and try again."""


class Environment(Protocol):
    name: str

    async def seed(self, key: EpisodeKey, public: PublicTask) -> object: ...

    def tool_schemas(self, state: object) -> list[dict[str, Any]]: ...

    async def execute(self, state: object, name: str, args: dict[str, Any]) -> object: ...

    async def close(self, key: EpisodeKey, state: object) -> None: ...
