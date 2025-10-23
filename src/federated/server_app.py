"""Flower ``ServerApp`` using Flower 1.13's Driver and RecordSet APIs.

The app runs the configured rounds, sends each client its own message, aggregates the
replies, and evaluates the global model on the experimenter's shared evaluation set.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from flwr.common import ConfigsRecord, Context, RecordSet
from flwr.server import Driver, ServerApp

from .model import parameters_record_to_weights, weights_to_parameters_record
from .strategy import ARRAYS_KEY, CONFIG_KEY, ConfigurableFedAvg

EvaluateFn = Callable[[int, list[np.ndarray]], dict[str, float]]


@dataclass(frozen=True)
class ServerSpec:
    """Everything the ServerApp needs; all values come from YAML."""

    num_rounds: int
    num_clients: int
    aggregation_rule: str
    trimmed_mean_beta: float
    fraction_evaluate: float
    train_config: dict[str, Any]
    evaluate_config: dict[str, Any]
    parameter_names: tuple[str, ...]


@dataclass
class ServerResult:
    """Filled in by the ServerApp after its final round."""

    final_weights: list[np.ndarray] | None = None
    strategy: ConfigurableFedAvg | None = None
    evaluations: dict[int, dict[str, float]] = field(default_factory=dict)
    train_metrics: dict[int, dict[str, float]] = field(default_factory=dict)


def make_server_app(
    spec: ServerSpec,
    initial_weights: list[np.ndarray],
    evaluate_fn: EvaluateFn | None,
    sink: ServerResult,
) -> ServerApp:
    """Build the ``ServerApp`` for one federated condition."""
    app = ServerApp()

    @app.main()
    def main(driver: Driver, context: Context) -> None:
        driver.set_run(context.run_id)
        strategy = ConfigurableFedAvg(
            aggregation_rule=spec.aggregation_rule,
            trimmed_mean_beta=spec.trimmed_mean_beta,
            num_clients=spec.num_clients,
            fraction_evaluate=spec.fraction_evaluate,
            fail_on_client_error=True,
        )
        weights = [np.array(value, copy=True) for value in initial_weights]
        if evaluate_fn is not None:
            sink.evaluations[0] = evaluate_fn(0, weights)

        node_ids = list(driver.get_node_ids())
        for server_round in range(1, spec.num_rounds + 1):
            train_config = ConfigsRecord(
                dict(spec.train_config) | {"server-round": server_round}
            )
            train_content = RecordSet(
                parameters_records={
                    ARRAYS_KEY: weights_to_parameters_record(weights, spec.parameter_names)
                },
                configs_records={CONFIG_KEY: train_config},
            )
            strategy.ledger.record_down(server_round, train_content, len(node_ids))
            train_messages = [
                driver.create_message(
                    train_content,
                    "train",
                    node_id,
                    group_id=str(server_round),
                )
                for node_id in node_ids
            ]
            train_replies = list(driver.send_and_receive(train_messages))
            aggregated, metrics = strategy.aggregate_train(server_round, train_replies)
            if aggregated is None:
                raise RuntimeError(f"Flower returned no valid client updates in round {server_round}")
            weights = parameters_record_to_weights(aggregated)
            sink.train_metrics[server_round] = (
                {key: float(value) for key, value in metrics.items()} if metrics is not None else {}
            )

            if evaluate_fn is not None:
                sink.evaluations[server_round] = evaluate_fn(server_round, weights)

            if spec.fraction_evaluate > 0:
                evaluate_content = RecordSet(
                    parameters_records={
                        ARRAYS_KEY: weights_to_parameters_record(weights, spec.parameter_names)
                    },
                    configs_records={
                        CONFIG_KEY: ConfigsRecord(dict(spec.evaluate_config))
                    },
                )
                strategy.ledger.record_down(server_round, evaluate_content, len(node_ids))
                evaluate_messages = [
                    driver.create_message(
                        evaluate_content,
                        "evaluate",
                        node_id,
                        group_id=str(server_round),
                    )
                    for node_id in node_ids
                ]
                evaluate_replies = list(driver.send_and_receive(evaluate_messages))
                strategy.aggregate_evaluate(server_round, evaluate_replies)

        sink.final_weights = weights
        sink.strategy = strategy

    return app
