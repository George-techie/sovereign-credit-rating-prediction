"""Direction metrics, the outlook rule and the country-bootstrap intervals (Experiment A)."""

import numpy as np
import pandas as pd

from src.annual_experiment import direction_intervals, direction_metrics, outlook_rule


def test_precision_and_false_alarms_are_reported():
    true = np.array([-1, -1, 0, 0, 1, 0])
    predicted = np.array([-1, 0, -1, -1, 1, 1])
    row = direction_metrics(true, predicted, "m")
    assert row["Downgrade recall"] == 0.5          # 1 of 2 downgrades caught
    assert row["Downgrades flagged"] == 3
    assert row["Downgrade false alarms"] == 2
    assert row["Downgrade precision"] == round(1 / 3, 4)
    assert row["Upgrade recall"] == 1.0 and row["Upgrade false alarms"] == 1


def test_persistence_flags_nothing():
    row = direction_metrics(np.array([-1, 0, 1]), np.zeros(3, dtype=int), "persistence")
    assert row["Downgrades flagged"] == 0 and row["Downgrade precision"] is None
    assert row["Downgrade recall"] == 0.0


def test_outlook_rule_follows_the_outlook_sign():
    test = pd.DataFrame({"outlook_score": [-1, 0, 1, 0]})
    assert outlook_rule(test).tolist() == [-1, 0, 1, 0]


def test_bootstrap_intervals_contain_the_point_estimate():
    rng = np.random.default_rng(0)
    countries = np.repeat([f"c{i}" for i in range(30)], 6)
    true = rng.choice([-1, 0, 0, 0, 1], size=len(countries))
    predicted = np.where(rng.random(len(countries)) < 0.6, true, 0)
    test = pd.DataFrame({"country": countries, "next_direction": true})
    out = direction_intervals(test, {"m": predicted}, n_boot=300)
    point = direction_metrics(true, predicted, "m")["Downgrade recall"]
    row = out.iloc[0]
    assert row["Downgrade recall low"] <= point <= row["Downgrade recall high"]
    assert row["Downgrade recall high"] - row["Downgrade recall low"] > 0
