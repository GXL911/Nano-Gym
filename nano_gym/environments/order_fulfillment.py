"""A small authoritative World and an independent state-based Verifier."""
from dataclasses import dataclass
from typing import Any

from nano_gym.contracts import EpisodeKey, PrivateSpec, PublicTask, Task, VerificationResult
from nano_gym.environment import ToolBusinessError


@dataclass
class OrderWorld:
    key: EpisodeKey
    order_id: str
    quantity: int = 2
    available: int = 5
    reserved: int = 0
    shipped: int = 0
    status: str = "pending"
    closed: bool = False

    def snapshot(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in (
            "order_id", "quantity", "available", "reserved", "shipped", "status",
        )}


class OrderEnvironment:
    name = "order_fulfillment"

    async def seed(self, key: EpisodeKey, public: PublicTask) -> OrderWorld:
        return OrderWorld(key=key, order_id=key.task_id)

    def tool_schemas(self, state: OrderWorld) -> list[dict[str, Any]]:
        self._require_open(state)
        return [{
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
        } for name, description in (
            ("reserve_order", "Reserve stock for an order."),
            ("ship_order", "Ship an order that has reserved stock."),
        )]

    async def execute(self, state: OrderWorld, name: str, args: dict[str, Any]) -> object:
        self._require_open(state)
        if args["order_id"] != state.order_id:
            raise ToolBusinessError("unknown_order")
        if name == "reserve_order":
            if state.status == "pending":
                if state.available < state.quantity:
                    raise ToolBusinessError("insufficient_stock")
                state.available -= state.quantity
                state.reserved += state.quantity
                state.status = "reserved"
            # Repeating reserve on an already reserved/shipped order is a no-op.
        elif name == "ship_order":
            if state.status == "pending":
                raise ToolBusinessError("order_not_reserved")
            if state.status == "reserved":
                state.reserved -= state.quantity
                state.shipped += state.quantity
                state.status = "shipped"
        else:
            raise ToolBusinessError("unknown_tool")
        return state.snapshot()

    async def close(self, key: EpisodeKey, state: OrderWorld) -> None:
        if state.key != key:
            raise ValueError("cannot close a different Episode's state")
        state.closed = True  # Local, idempotent close; business state remains inspectable.

    @staticmethod
    def _require_open(state: OrderWorld) -> None:
        if state.closed:
            raise RuntimeError("environment_closed")


class OrderVerifier:
    async def verify(
        self, public: PublicTask, private: PrivateSpec, state: object,
        trace: dict[str, Any] | None = None,
    ) -> VerificationResult:
        if not isinstance(state, OrderWorld):
            raise ValueError("authoritative order state unavailable")
        actual = state.snapshot()
        expected = private.expected_final_state
        if private.scoring_rule != "order_state_v1" or set(expected) != set(actual):
            raise ValueError("unsupported or incomplete order scoring specification")
        components = {
            name: float(type(actual[name]) is type(value) and actual[name] == value)
            for name, value in expected.items()
        }
        stock = [actual[name] for name in ("available", "reserved", "shipped")]
        expected_total = sum(expected[name] for name in ("available", "reserved", "shipped"))
        components["stock_conservation"] = float(
            all(type(value) is int and value >= 0 for value in stock)
            and sum(stock) == expected_total
        )
        return VerificationResult(float(all(components.values())), True, False, components)


def order_task(key: EpisodeKey | None = None) -> Task:
    key = key or EpisodeKey("order-demo", "orders", "O-101", "r0")
    return Task(
        key=key,
        public=PublicTask(
            prompt=f"Please ship order {key.task_id}.",
            tools_allowed=("reserve_order", "ship_order"),
        ),
        private=PrivateSpec({
            "order_id": key.task_id, "quantity": 2, "available": 3,
            "reserved": 0, "shipped": 2, "status": "shipped",
        }, "order_state_v1"),
        environment_name="order_fulfillment", task_version="1",
    )
