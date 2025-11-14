"""Run Flower 1.13 ClientApps synchronously through an in-process Driver.

Every message is serialized to protobuf bytes and parsed back in both directions. The
client therefore never holds a Python reference to a server object, and vice versa.
"""

from __future__ import annotations

import traceback
from collections.abc import Iterable
from uuid import uuid4

from flwr.client import ClientApp
from flwr.common import DEFAULT_TTL, Context, Error, Message, Metadata, RecordSet
from flwr.common.constant import ErrorCode
from flwr.common.serde import message_from_proto, message_to_proto
from flwr.common.typing import Run
from flwr.proto.message_pb2 import Message as ProtoMessage  # pylint: disable=E0611
from flwr.server import Driver, ServerApp

from src.common.logging_utils import get_logger
from src.common.seeding import derive_seed

LOGGER = get_logger(__name__)

SERVER_NODE_ID = 0
FIRST_NODE_ID = 101


def _wire_roundtrip(message: Message) -> tuple[Message, int]:
    """Serialize ``message`` to protobuf bytes and parse it back; return it and its size."""
    payload = message_to_proto(message).SerializeToString()
    return message_from_proto(ProtoMessage.FromString(payload)), len(payload)


class InProcessGrid(Driver):
    """A Flower ``Driver`` that invokes every client synchronously in this process."""

    def __init__(
        self, client_app: ClientApp, num_nodes: int, run_id: int, *, secret_seed: int
    ) -> None:
        if num_nodes <= 0:
            raise ValueError("num_nodes must be positive")
        self._client_app = client_app
        self._run = Run.create_empty(run_id=int(run_id))
        self._node_ids = [FIRST_NODE_ID + i for i in range(int(num_nodes))]
        self._contexts = {
            node_id: Context(
                run_id=int(run_id),
                node_id=node_id,
                node_config={
                    "partition-id": i,
                    "num-partitions": int(num_nodes),
                    "client-secret-seed": derive_seed(int(secret_seed), "client-secret", i),
                },
                state=RecordSet(),
                run_config={},
            )
            for i, node_id in enumerate(self._node_ids)
        }
        self._replies: dict[str, Message] = {}
        self.wire_bytes_down = 0
        self.wire_bytes_up = 0
        self.messages_delivered = 0

    def set_run(self, run_id: int) -> None:
        """Set the run descriptor used to create messages."""
        self._run = Run.create_empty(run_id=int(run_id))

    @property
    def run(self) -> Run:
        """The run this driver operates in."""
        return self._run

    def create_message(
        self,
        content: RecordSet,
        message_type: str,
        dst_node_id: int,
        group_id: str,
        ttl: float | None = None,
    ) -> Message:
        """Create a server-to-client message."""
        metadata = Metadata(
            run_id=self._run.run_id,
            message_id="",
            src_node_id=SERVER_NODE_ID,
            dst_node_id=dst_node_id,
            reply_to_message="",
            group_id=group_id,
            ttl=DEFAULT_TTL if ttl is None else ttl,
            message_type=message_type,
        )
        return Message(metadata=metadata, content=content)

    def get_node_ids(self) -> list[int]:
        """Return all nodes; the in-process clients are always available."""
        return list(self._node_ids)

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        """Deliver messages synchronously and store their replies."""
        message_ids: list[str] = []
        for message in messages:
            message_id = str(uuid4())
            message.metadata.__dict__["_message_id"] = message_id
            delivered, size = _wire_roundtrip(message)
            self.wire_bytes_down += size
            context = self._contexts.get(delivered.metadata.dst_node_id)
            if context is None:
                reply = delivered.create_error_reply(
                    Error(ErrorCode.CLIENT_APP_RAISED_EXCEPTION, "unknown destination node")
                )
            else:
                try:
                    reply = self._client_app(delivered, context)
                except Exception as exc:  # noqa: BLE001 - return a Flower error reply
                    LOGGER.error("ClientApp raised on node %s: %s", context.node_id, exc)
                    reason = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                    reply = delivered.create_error_reply(
                        Error(ErrorCode.CLIENT_APP_RAISED_EXCEPTION, reason)
                    )
            reply.metadata.__dict__["_message_id"] = str(uuid4())
            returned, size = _wire_roundtrip(reply)
            self.wire_bytes_up += size
            self._replies[message_id] = returned
            self.messages_delivered += 1
            message_ids.append(message_id)
        return message_ids

    def pull_messages(self, message_ids: Iterable[str]) -> Iterable[Message]:
        """Return and remove replies corresponding to the requested message ids."""
        return [
            self._replies.pop(message_id)
            for message_id in message_ids
            if message_id in self._replies
        ]

    def send_and_receive(
        self, messages: Iterable[Message], *, timeout: float | None = None
    ) -> Iterable[Message]:
        """Push then pull; delivery is synchronous, so ``timeout`` is not reached."""
        del timeout
        return self.pull_messages(self.push_messages(messages))


def run_inprocess(
    server_app: ServerApp,
    client_app: ClientApp,
    num_supernodes: int,
    run_id: int,
    *,
    secret_seed: int,
) -> InProcessGrid:
    """Run the Flower apps against in-process nodes and return the driver."""
    driver = InProcessGrid(client_app, num_supernodes, run_id, secret_seed=secret_seed)
    driver.set_run(run_id)
    context = Context(
        run_id=int(run_id),
        node_id=SERVER_NODE_ID,
        node_config={},
        state=RecordSet(),
        run_config={},
    )
    server_app(driver, context)
    return driver


def ray_available() -> bool:
    """True if Flower's Ray simulation engine can be imported."""
    try:
        import ray  # noqa: F401
        from flwr.simulation import run_simulation  # noqa: F401
    except ImportError:
        return False
    return True


def run_with_ray(server_app: ServerApp, client_app: ClientApp, num_supernodes: int) -> None:
    """Run the same apps on Flower's optional Ray simulation engine."""
    from flwr.simulation import run_simulation

    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=int(num_supernodes),
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )
