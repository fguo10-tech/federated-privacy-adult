"""Externally reported reference values, transcribed once.

This module is the single place where externally reported values enter the code base.
Table builders read the ``Paper-reported`` column from
here and the ``Reproduced`` column from result CSV files, so the two can never
be mixed up by a copy-paste slip.

All values below are ``[Paper-reported]``. None of them was produced by this
repository. Values read off a figure (rather than a table) are approximate and
are marked as such.

"""

from __future__ import annotations

from typing import Final

# Reported experimental values.
PAPER_TABLE1: Final[dict[str, dict[str, float]]] = {
    "SVM": {"accuracy": 0.3124, "precision": 0.1032, "recall": 0.2987, "f1": 0.1543},
    "RF": {"accuracy": 0.3278, "precision": 0.1147, "recall": 0.3156, "f1": 0.1679},
    "DT": {"accuracy": 0.2945, "precision": 0.0978, "recall": 0.2764, "f1": 0.1432},
    "Ours (federated)": {"accuracy": 0.35, "precision": 0.1255, "recall": 0.35, "f1": 0.1815},
}

# Training length reported with the experimental values.
PAPER_TRAINING_EPOCHS: Final = 100
