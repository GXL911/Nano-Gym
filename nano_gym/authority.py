"""Built-in state codecs and their offline scorers."""
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, fields

from nano_gym.contracts import EpisodeKey, VerificationResult
from nano_gym.environments.order_fulfillment import OrderVerifier, OrderWorld
from nano_gym.environments.simple_tool_call import WeatherReceipt, WeatherVerifier, WeatherWorld


@dataclass(frozen=True)
class AuthorityCodec:
    environment_name: str
    world_type: type
    verifier_type: type
    verifier_id: str
    verifier_method: Callable[..., Awaitable[VerificationResult]]

    def restore(self, data: dict):
        if set(data) != {field.name for field in fields(self.world_type)}:
            raise ValueError("snapshot state fields do not match the codec")
        data = dict(data, key=EpisodeKey(**data["key"]))
        if self.world_type is WeatherWorld:
            if not isinstance(data["_receipts"], list):
                raise ValueError("weather receipts must be an array")
            data["_receipts"] = [WeatherReceipt(**item) for item in data["_receipts"]]
        return self.world_type(**data)

    def identify_verifier(self, verifier) -> str | None:
        if type(verifier) is self.verifier_type:
            method = verifier.verify
            if (getattr(method, "__self__", None) is verifier
                    and getattr(method, "__func__", None) is self.verifier_method):
                return self.verifier_id
        return None


AUTHORITY_CODECS = {
    "order_world/1": AuthorityCodec(
        "order_fulfillment", OrderWorld, OrderVerifier, "nano-gym/order-state/1", OrderVerifier.verify,
    ),
    "weather_world/1": AuthorityCodec(
        "simple_tool_call", WeatherWorld, WeatherVerifier, "nano-gym/weather-execution/1", WeatherVerifier.verify,
    ),
}
