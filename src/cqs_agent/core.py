from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class QueueAudit:
    selected_count: int
    selected_events: float
    total_events: float
    capture: float


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def select_top_fraction(
    frame: pd.DataFrame,
    score_col: str,
    fraction: float,
    selected_col: str = "selected",
) -> pd.DataFrame:
    """Select the highest-scoring rows under a fixed review fraction."""

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1].")
    _require_columns(frame, [score_col])

    out = frame.copy()
    k = int(np.ceil(fraction * len(out)))
    order = out[score_col].to_numpy().argsort(kind="mergesort")[::-1]
    selected = np.zeros(len(out), dtype=bool)
    selected[order[:k]] = True
    out[selected_col] = selected
    return out


def capture_rate(
    frame: pd.DataFrame,
    event_col: str,
    selected_col: str = "selected",
) -> QueueAudit:
    """Compute selected event capture for a fixed-capacity queue."""

    _require_columns(frame, [event_col, selected_col])
    total_events = float(frame[event_col].sum())
    selected_events = float(frame.loc[frame[selected_col], event_col].sum())
    capture = selected_events / total_events if total_events > 0 else np.nan
    return QueueAudit(
        selected_count=int(frame[selected_col].sum()),
        selected_events=selected_events,
        total_events=total_events,
        capture=float(capture),
    )


def event_gain(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    event_col: str,
    selected_col: str = "selected",
) -> float:
    """Return the selected event-count gain over a reference queue."""

    candidate_audit = capture_rate(candidate, event_col, selected_col)
    reference_audit = capture_rate(reference, event_col, selected_col)
    return candidate_audit.selected_events - reference_audit.selected_events


def calibration_gaps(
    frame: pd.DataFrame,
    probability_col: str,
    event_col: str,
    exposure_col: str,
    bins: int = 10,
) -> pd.DataFrame:
    """Estimate bin-level absolute calibration gaps."""

    _require_columns(frame, [probability_col, event_col, exposure_col])
    if bins < 2:
        raise ValueError("bins must be at least 2.")

    out = frame.copy()
    out["_risk_bin"] = pd.qcut(
        out[probability_col].rank(method="first"),
        q=bins,
        labels=False,
        duplicates="drop",
    )

    rows = []
    for risk_bin, group in out.groupby("_risk_bin", sort=True):
        exposure = float(group[exposure_col].sum())
        predicted = float((group[probability_col] * group[exposure_col]).sum())
        observed = float(group[event_col].sum())
        predicted_rate = predicted / exposure if exposure > 0 else np.nan
        observed_rate = observed / exposure if exposure > 0 else np.nan
        rows.append(
            {
                "risk_bin": int(risk_bin),
                "rows": int(len(group)),
                "exposure": exposure,
                "predicted_rate": predicted_rate,
                "observed_rate": observed_rate,
                "gap": abs(predicted_rate - observed_rate),
            }
        )
    return pd.DataFrame(rows)


def lower_event_mass_score(
    frame: pd.DataFrame,
    probability_col: str,
    exposure_col: str,
    gap_table: pd.DataFrame,
    bins: int = 10,
    output_col: str = "lower_event_mass",
) -> pd.DataFrame:
    """Compute n_i * max(p_hat_i - epsilon_bin, 0)."""

    _require_columns(frame, [probability_col, exposure_col])
    _require_columns(gap_table, ["risk_bin", "gap"])

    out = frame.copy()
    out["_risk_bin"] = pd.qcut(
        out[probability_col].rank(method="first"),
        q=bins,
        labels=False,
        duplicates="drop",
    )
    gaps = dict(zip(gap_table["risk_bin"], gap_table["gap"]))
    epsilon = out["_risk_bin"].map(gaps).fillna(0.0).to_numpy()
    probability = out[probability_col].to_numpy()
    exposure = out[exposure_col].to_numpy()
    out[output_col] = exposure * np.maximum(probability - epsilon, 0.0)
    return out.drop(columns=["_risk_bin"])
