"""Flower message aggregation for configurable federated averaging.

Flower 1.13 exposes messages through ``Driver`` and ``RecordSet``. This strategy keeps
the benchmark's deterministic aggregation, failure handling and communication accounting
independent of Flower's legacy ``ClientProxy`` training loop.
"""

from __future__ import annotations

from collections.abc import Iterable

from flwr.common import Message, MetricsRecord, ParametersRecord

from src.common.logging_utils import get_logger

from .aggregation import aggregate
from .communication import CommunicationLedger
from .model import parameters_record_to_weights, weights_to_parameters_record

LOGGER = get_logger(__name__)

PARTITION_KEY = "partition-id"
NUM_EXAMPLES_KEY = "num-examples"
ARRAYS_KEY = "arrays"
CONFIG_KEY = "config"
METRICS_KEY = "metrics"


class ClientFailure(RuntimeError):
    """A client replied with an error; experiments fail loudly instead of silently shrinking."""


class ConfigurableFedAvg:
    """Flower-message aggregation with a configurable, order-independent rule."""

    def __init__(
        self,
        *,
        aggregation_rule: str,
        trimmed_mean_beta: float,
        num_clients: int,
        fraction_evaluate: float,
        fail_on_client_error: bool,
    ) -> None:
        self.num_clients = int(num_clients)
        self.fraction_evaluate = float(fraction_evaluate)
        self.aggregation_rule = aggregation_rule
        self.trimmed_mean_beta = float(trimmed_mean_beta)
        self.fail_on_client_error = fail_on_client_error
        self.client_history: dict[int, list[dict[str, float]]] = {}
        self.client_eval_history: dict[int, list[dict[str, float]]] = {}
        self.ledger = CommunicationLedger()

    def _valid_sorted(self, replies: Iterable[Message]) -> list[Message]:
        valid: list[Message] = []
        errors: list[Message] = []
        for reply in replies:
            (errors if reply.has_error() else valid).append(reply)
        if errors and self.fail_on_client_error:
            reasons = "; ".join(str(message.error.reason) for message in errors)
            raise ClientFailure(f"{len(errors)} client(s) failed: {reasons}")
        return sorted(valid, key=_partition_id)

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ParametersRecord | None, MetricsRecord | None]:
        """Aggregate client updates after sorting replies by partition id."""
        valid = self._valid_sorted(replies)
        if not valid:
            return None, None

        contents = [message.content for message in valid]
        records = [content.parameters_records[ARRAYS_KEY] for content in contents]
        keys = list(records[0].keys())
        updates = [parameters_record_to_weights(record) for record in records]
        metrics = [content.metrics_records[METRICS_KEY] for content in contents]
        counts = [int(metric[NUM_EXAMPLES_KEY]) for metric in metrics]
        ids = [int(metric[PARTITION_KEY]) for metric in metrics]
        combined = aggregate(
            self.aggregation_rule, updates, counts, ids, beta=self.trimmed_mean_beta
        )

        for content in contents:
            self.ledger.record_up(server_round, content)
        self.client_history[server_round] = [
            {key: _scalar(value) for key, value in metric.items()} for metric in metrics
        ]
        return (
            weights_to_parameters_record(combined, keys),
            _weighted_metrics(metrics, counts),
        )

    def aggregate_evaluate(
        self, server_round: int, replies: Iterable[Message]
    ) -> MetricsRecord | None:
        """Keep per-client evaluation metrics and compute their sample-weighted mean."""
        valid = self._valid_sorted(replies)
        if not valid:
            return None
        metrics = [message.content.metrics_records[METRICS_KEY] for message in valid]
        counts = [int(metric[NUM_EXAMPLES_KEY]) for metric in metrics]
        for message in valid:
            self.ledger.record_up(server_round, message.content)
        self.client_eval_history[server_round] = [
            {key: _scalar(value) for key, value in metric.items()} for metric in metrics
        ]
        return _weighted_metrics(metrics, counts)


def _partition_id(message: Message) -> int:
    metric = message.content.metrics_records[METRICS_KEY]
    return int(metric[PARTITION_KEY])


def _scalar(value: int | float) -> float:
    if isinstance(value, bool):
        raise TypeError("per-client metrics must be numeric scalars, not bools")
    return float(value)


def _weighted_metrics(metrics: list[MetricsRecord], counts: list[int]) -> MetricsRecord:
    total = sum(counts)
    if total <= 0:
        raise ValueError("client example counts must sum to a positive value")
    shared_keys = set.intersection(*(set(record.keys()) for record in metrics))
    values = {
        key: sum(
            _scalar(record[key]) * count for record, count in zip(metrics, counts, strict=True)
        )
        / total
        for key in shared_keys
        if all(
            isinstance(record[key], int | float) and not isinstance(record[key], bool)
            for record in metrics
        )
    }
    return MetricsRecord(values)
