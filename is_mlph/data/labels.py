"""Label rules. tau and the scaling come from SAGI-D TRAINING rows only. See DECISIONS.md."""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LabelRule:
    tau_raw: float      # edits at or above this raw delta are semantic_edit
    low: float          # raw delta that becomes 0 after scaling
    high: float         # raw delta that becomes 1 after scaling
    median_raw: float   # the spec's original rule, kept only as a sensitivity check
    n_harmless: int
    n_edits: int

    def scale(self, raw) -> np.ndarray:
        return np.clip((np.asarray(raw, dtype=float) - self.low) / (self.high - self.low), 0.0, 1.0)

    @property
    def tau_scaled(self) -> float:
        return float(self.scale(self.tau_raw))

    def to_dict(self) -> dict:
        return {**asdict(self), "tau_scaled": self.tau_scaled}


def is_train(df: pd.DataFrame) -> pd.Series:
    return (df["dataset"] == "sagi_d") & (df["split"] == "train")


def fit_rule(df: pd.DataFrame, percentile: float = 95.0, min_rows: int = 20) -> LabelRule:
    """df needs dataset, split, kind ('edit' or 'harmless') and delta_raw. Other splits are ignored.

    Harmless deltas must come from the same mask crop as the edit deltas. Scaling uses the 1st and
    99th percentile of the training edits, so a few extreme values do not set the range.
    """
    train = df[is_train(df) & df["delta_raw"].notna()]
    harmless = train.loc[train["kind"] == "harmless", "delta_raw"]
    edits = train.loc[train["kind"] == "edit", "delta_raw"]
    if len(harmless) < min_rows or len(edits) < min_rows:
        raise ValueError(f"too few training rows: {len(harmless)} harmless, {len(edits)} edits")
    low, high = np.percentile(edits, [1, 99])
    if high <= low:
        raise ValueError("the training edit deltas have no spread")
    return LabelRule(tau_raw=float(np.percentile(harmless, percentile)), low=float(low), high=float(high),
                     median_raw=float(edits.median()), n_harmless=len(harmless), n_edits=len(edits))


def apply_rule(df: pd.DataFrame, rule: LabelRule) -> pd.DataFrame:
    """Adds semantic_delta, label and label_median.

    Harmless copies are harmless_regen because of how they were made, whatever their CLIP delta is.
    An edit without a delta (for example an empty mask) is ambiguous. It is never called harmless.
    label_median is only for the sensitivity check.
    """
    out = df.copy()
    edit, known = out["kind"] == "edit", out["delta_raw"].notna()
    out["semantic_delta"] = np.where(known, rule.scale(out["delta_raw"].fillna(rule.low)), np.nan)
    out["label"] = np.where(~edit, "harmless_regen",
                            np.where(known & (out["delta_raw"] >= rule.tau_raw), "semantic_edit", "ambiguous"))
    out["label_median"] = np.where(~edit, "harmless_regen",
                                   np.where(~known, "ambiguous",
                                            np.where(out["delta_raw"] >= rule.median_raw,
                                                     "semantic_edit", "harmless_regen")))
    return out
