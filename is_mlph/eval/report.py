"""Tables for the evaluation. Every function takes thresholds that were fitted on validation pairs."""
import numpy as np
import pandas as pd

from is_mlph.eval.metrics import auc, fit_threshold, flag_rate, grouped_bootstrap

AREA_EDGES = [0.0, 0.01, 0.03, 0.05, 0.10, 0.15, 1.0]
AREA_NAMES = ["0-1%", "1-3%", "3-5%", "5-10%", "10-15%", "over 15%"]


def validation_thresholds(val: pd.DataFrame, methods: list[str], max_fpr: float = 0.01) -> dict[str, float]:
    """One threshold per method, from SAGI-D validation benign pairs only."""
    if not ((val["dataset"] == "sagi_d") & (val["split"] == "val")).all():
        raise ValueError("thresholds may only use SAGI-D validation pairs")
    benign = val[val["label"] == "benign"]
    return {m: fit_threshold(benign[m], max_fpr) for m in methods}


def detection_row(df: pd.DataFrame, method: str, threshold: float, n_boot: int = 1000, seed: int = 0,
                  negative: str = "benign") -> dict:
    """Semantic edits against one kind of negative. Intervals resample whole source photos."""
    data = df[df["label"].isin([negative, "semantic_edit"])]
    score = data[method].to_numpy(float)
    edit = (data["label"] == "semantic_edit").to_numpy()
    groups = data["source_id"].to_numpy()
    if not edit.any() or edit.all():
        raise ValueError("both semantic edits and negatives are needed")

    stats = {"tpr": lambda i: flag_rate(score[i][edit[i]], threshold),
             "fpr": lambda i: flag_rate(score[i][~edit[i]], threshold),
             "auc": lambda i: auc(score[i][~edit[i]], score[i][edit[i]])}
    everything = np.arange(len(data))
    row = {"method": method, "negatives": negative, "edits": int(edit.sum()),
           "n_negatives": int((~edit).sum()), "photos": len(np.unique(groups)), "threshold": threshold}
    for name, stat in stats.items():
        low, high, used = grouped_bootstrap(groups, stat, n_boot, seed)
        row.update({name: stat(everything), f"{name}_low": low, f"{name}_high": high,
                    f"{name}_resamples": used})
    return row


def all_edits_table(used: pd.DataFrame, left_out: pd.DataFrame, methods: list[str],
                    thresholds: dict[str, float], n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Detection of the edits that the label rule leaves out (ambiguous), and of all real edits.

    Leaving out edits can make the main test easier, so this shows the effect. Ambiguous edits are real
    AI edits, and some of them hardly change the content. The benign pairs and thresholds do not change.
    """
    if not (left_out["label"] == "ambiguous").all():
        raise ValueError("only ambiguous edits may be added")
    extra = left_out.assign(label="semantic_edit")
    views = {"all real edits": pd.concat([used[used["label"].isin(["benign", "semantic_edit"])], extra])}
    if len(extra):
        views["ambiguous edits only"] = pd.concat([used[used["label"] == "benign"], extra])
    return pd.DataFrame([{"edits_used": view, **detection_row(d.reset_index(drop=True), m, thresholds[m],
                                                              n_boot, seed)}
                         for view, d in views.items() for m in methods])


def area_table(df: pd.DataFrame, methods: list[str], thresholds: dict[str, float]) -> pd.DataFrame:
    """TPR and AUC per edited-area bucket. Benign pairs are the same in every bucket."""
    edits = df[df["label"] == "semantic_edit"]
    bucket = pd.cut(edits["edit_area_fraction"], AREA_EDGES, labels=AREA_NAMES, include_lowest=True)
    benign = df[df["label"] == "benign"]
    rows = []
    for name in AREA_NAMES:
        part = edits[(bucket == name).to_numpy()]
        for m in methods:
            rows.append({"area": name, "edits": len(part), "method": m,
                         "tpr": flag_rate(part[m], thresholds[m]) if len(part) else np.nan,
                         "auc": auc(benign[m], part[m]) if len(part) else np.nan})
    return pd.DataFrame(rows)


def attacker_table(df: pd.DataFrame, methods: list[str], thresholds: dict[str, float]) -> pd.DataFrame:
    """Hardest-of-N from the real pool: one pick per reference, chosen separately for each method.

    The attacker submits the semantic edit with the lowest score. It evades if it is not flagged.
    Only edits labelled semantic_edit count, so every pick has semantic_delta >= tau. Evasion over
    all edits is included too, because a pool of one edit gives the attacker no choice.
    """
    edits = df[df["label"] == "semantic_edit"]
    if edits.empty:
        raise ValueError("no semantic edits")
    sizes = edits.groupby("ref_id").size()
    rows = []
    for m in methods:
        evades = edits.groupby("ref_id")[m].min() <= thresholds[m]
        multi = evades[sizes.reindex(evades.index) >= 2]
        rows.append({"method": m, "refs": len(evades), "mean_n": sizes.mean(), "max_n": int(sizes.max()),
                     "evasion_all_edits": float((edits[m] <= thresholds[m]).mean()),
                     "evasion_hardest": float(evades.mean()), "refs_n_2_or_more": len(multi),
                     "evasion_hardest_n_2_or_more": float(multi.mean()) if len(multi) else np.nan})
    return pd.DataFrame(rows)
