from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cqs_agent import (  # noqa: E402
    calibration_gaps,
    capture_rate,
    event_gain,
    lower_event_mass_score,
    select_top_fraction,
)


def synthetic_panel(seed: int = 7, rows: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    exposure = rng.integers(5, 90, size=rows)
    weather_pressure = rng.beta(2.0, 5.0, size=rows)
    demand_pressure = exposure / exposure.max()
    probability = np.clip(0.015 + 0.08 * weather_pressure + 0.05 * demand_pressure, 0, 0.35)
    events = rng.binomial(exposure, probability)
    return pd.DataFrame(
        {
            "airport_hour": np.arange(rows),
            "exposure": exposure,
            "p_hat": probability,
            "events": events,
            "event_mass": exposure * probability,
        }
    )


def main() -> None:
    panel = synthetic_panel()

    cqs_queue = select_top_fraction(panel, "event_mass", fraction=0.10)
    probability_queue = select_top_fraction(panel, "p_hat", fraction=0.10)

    cqs_audit = capture_rate(cqs_queue, "events")
    probability_audit = capture_rate(probability_queue, "events")
    gain = event_gain(cqs_queue, probability_queue, "events")

    gaps = calibration_gaps(panel, "p_hat", "events", "exposure", bins=10)
    robust_panel = lower_event_mass_score(panel, "p_hat", "exposure", gaps, bins=10)
    robust_queue = select_top_fraction(robust_panel, "lower_event_mass", fraction=0.10)
    robust_audit = capture_rate(robust_queue, "events")

    print("CQS-Agent synthetic smoke test")
    print(f"Rows: {len(panel)}")
    print(f"CQS capture: {cqs_audit.capture:.4f}")
    print(f"Probability-queue capture: {probability_audit.capture:.4f}")
    print(f"Selected event gain: {gain:.0f}")
    print(f"Robust lower-score capture: {robust_audit.capture:.4f}")

    if not cqs_audit.selected_count == probability_audit.selected_count:
        raise SystemExit("Queue sizes differ.")
    if not np.isfinite(cqs_audit.capture):
        raise SystemExit("CQS capture is not finite.")
    if gaps["gap"].isna().any():
        raise SystemExit("Calibration gap table contains missing values.")


if __name__ == "__main__":
    main()
