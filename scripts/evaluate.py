"""Phase 5: evaluate one trained run and every baseline on the same pairs.

python scripts/evaluate.py --run main

Thresholds come from SAGI-D validation benign pairs (1% FPR) and stay the same for all test sets. The
localization cut-off is fixed at 0.5. Run score_baselines.py first. Tables go to outputs/eval/<run>/.
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import confusion_matrix, f1_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.baselines.madphash_lite import STORED_BITS  # noqa: E402
from is_mlph.baselines.scoring import BITS, NOT_AVAILABLE  # noqa: E402
from is_mlph.data.compact import load_compact  # noqa: E402
from is_mlph.data.feature_cache import FeatureCache  # noqa: E402
from is_mlph.eval.metrics import localization_scores  # noqa: E402
from is_mlph.eval.report import (all_edits_table, area_table, attacker_table,  # noqa: E402
                                 detection_row, validation_thresholds)
from is_mlph.training import LABELS, SEMANTIC, PairTable, build_models, loss_config, predict  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402

OURS = ["hash_score", "head_score"]
PIECE = 800   # references per piece, to keep RAM use low


def eval_set(df: pd.DataFrame) -> np.ndarray:
    """MagicBrush turn 1 is separate because of the watermark (see DECISIONS.md)."""
    magic = np.where(df["turn"] == 1, "magicbrush_turn1", "magicbrush_later")
    return np.where(df["dataset"] == "magicbrush", magic, df["dataset"] + "_" + df["split"])


def run_model(df: pd.DataFrame, net, head, lc, load, grids) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Scores for every labelled pair, with predicted and target maps in the same order."""
    frames, maps, targets = [], [], []
    refs = df["ref_id"].drop_duplicates().tolist()
    for s in range(0, len(refs), PIECE):
        table = PairTable.build(df[df["ref_id"].isin(refs[s:s + PIECE])], load, grids)
        pred = predict(net, head, table, lc)
        frame = table.frame.copy()
        for name in OURS:
            frame[name] = pred[name]
        frame["predicted_class"] = pred["prob"].argmax(1)
        frame["class"] = table.label
        frames.append(frame)
        maps.append(pred["loc_prob"])
        targets.append(table.target)
    return pd.concat(frames, ignore_index=True), np.concatenate(maps), np.concatenate(targets)


def score_ambiguous(df: pd.DataFrame, net, head, lc, load) -> pd.DataFrame:
    """IS-MLPH scores for the edits that the label rule leaves out.

    The scores use only the two images. The class needed by PairTable is a placeholder with an empty
    mask, and it is removed afterwards.
    """
    edits = df[df["label"] == "ambiguous"]
    if edits.empty:
        return edits.assign(**{m: 0.0 for m in OURS})
    out, _, _ = run_model(edits.assign(label="harmless_regen"), net, head, lc, load, {})
    return out.drop(columns=["class", "predicted_class"]).assign(label="ambiguous")


def add_scores(res: pd.DataFrame, scores: pd.DataFrame, methods: list[str], hint: str) -> pd.DataFrame:
    """Adds saved scores by image_id. Every pair must have one, and the order must not change."""
    order = res["image_id"].tolist()
    res = res.merge(scores, on="image_id", how="left", validate="one_to_one")
    if res["image_id"].tolist() != order or res[methods].isna().any().any():
        raise SystemExit(f"scores are missing for some pairs. {hint}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--labels", default="data/labeled.parquet")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--scores", default="baseline_scores", help="baseline folder inside cache/")
    args = ap.parse_args()

    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    start = time.perf_counter()
    state = torch.load(ROOT / "outputs" / "checkpoints" / args.run / "best.pt", weights_only=True)
    cfg = json.loads(state["config"])   # the exact settings the run was trained with
    labels = ROOT / args.labels
    rule = json.loads(labels.with_suffix(".json").read_text(encoding="utf-8"))
    if abs(rule["tau_scaled"] - state["tau_scaled"]) > 1e-9:
        raise SystemExit("the labels have changed since this run was trained")
    net, head = build_models(cfg)
    net.load_state_dict(state["net"])
    head.load_state_dict(state["head"])
    lc = loss_config(cfg, state["tau_scaled"])

    feat = cfg["features"]
    cache_dir = ROOT / cfg["paths"]["cache"]
    cache = FeatureCache(cache_dir / f"{feat['model'].split('/')[-1]}_{feat['size']}")
    stored = np.load(labels.with_suffix(".grids.npz"))
    grids = dict(zip(stored["ids"].tolist(), stored["grids"]))

    df = pd.read_parquet(labels)
    df = df[df["split"] != "train"].copy()
    df["set"] = eval_set(df)
    left_out = df[df["label"] == "ambiguous"].groupby("set").size().to_dict()
    def load(ids):
        return load_compact(ids, cache, net, cfg["objects"]["k"])

    res, maps, targets = run_model(df, net, head, lc, load, grids)
    ambiguous = score_ambiguous(df, net, head, lc, load)

    parts = sorted((cache_dir / args.scores).glob("part_*.parquet"))
    if not parts:
        raise SystemExit("no baseline scores were found. Run score_baselines.py first.")
    base = pd.concat([pd.read_parquet(p) for p in parts])
    hint = "Run score_baselines.py again."
    res = add_scores(res, base, list(BITS), hint)
    ambiguous = add_scores(ambiguous, base, list(BITS), hint)

    methods = OURS + list(BITS)
    bits = {**BITS, **{m: net.cfg.total_bits for m in OURS}}
    # optional baseline: used only if every evaluated pair has a score
    mad = sorted((cache_dir / "madphash_scores").glob("part_*.parquet"))
    if mad:
        mad_scores = pd.concat([pd.read_parquet(p) for p in mad])
        hint = "Run madphash_lite.py score again."
        res = add_scores(res, mad_scores, ["madphash_lite"], hint)
        ambiguous = add_scores(ambiguous, mad_scores, ["madphash_lite"], hint)
        methods.append("madphash_lite")
        bits["madphash_lite"] = STORED_BITS
    print(f"MADPHash-lite (reduced reimplementation) included: {bool(mad)}")
    thresholds = validation_thresholds(res[res["set"] == "sagi_d_val"], methods)
    out = ROOT / cfg["paths"]["outputs"] / "eval" / args.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    res.to_parquet(out / "scores.parquet", index=False)
    ambiguous.to_parquet(out / "scores_ambiguous.parquet", index=False)

    detection, areas, attacks, everything, extra = [], [], [], [], {"run": args.run, "ambiguous_left_out": left_out,
                                                    "baselines_not_available": list(NOT_AVAILABLE)}
    for name, part in res[res["set"] != "sagi_d_val"].groupby("set"):
        # three kinds of negatives: all benign variants, only size_match, and harmless regeneration
        views = {"all benign": (part, "benign"), "harmless_regen": (part, "harmless_regen"),
                 "size_match only": (part[(part["label"] != "benign")
                                          | part["op"].str.startswith("size_match")], "benign")}
        for view, (data, negative) in views.items():
            if not (data["label"] == negative).any() or not (data["label"] == "semantic_edit").any():
                continue
            for m in methods:
                row = detection_row(data, m, thresholds[m], args.bootstrap, cfg["seed"], negative)
                detection.append({"set": name, "view": view, "bits": bits[m], **row})
        everything.append(all_edits_table(part, ambiguous[ambiguous["set"] == name], methods, thresholds,
                                          args.bootstrap, cfg["seed"]).assign(set=name))
        areas.append(area_table(part, methods, thresholds).assign(set=name))
        attacks.append(attacker_table(part, methods, thresholds).assign(set=name))

        edit = part.index[part["class"] == SEMANTIC]
        edit = edit[(targets[edit] >= 0.5).any(axis=(1, 2))]
        info = {"localization_0.5": localization_scores(maps[edit] >= 0.5, targets[edit] >= 0.5)}
        info["edits_without_a_half_covered_cell"] = int((part["class"] == SEMANTIC).sum() - len(edit))
        quiet = part.index[part["class"] != SEMANTIC]
        info["benign_or_harmless_with_any_cell_flagged"] = float((maps[quiet] >= 0.5).any(axis=(1, 2)).mean())
        if cfg["train"]["classes"] == 3:
            present = sorted(part["class"].unique().tolist())
            info["classes_present"] = [k for k, v in LABELS.items() if v in present]
            info["macro_f1_over_present_classes"] = float(f1_score(
                part["class"], part["predicted_class"], labels=present, average="macro", zero_division=0))
            info["confusion_rows_true_columns_predicted"] = confusion_matrix(
                part["class"], part["predicted_class"], labels=list(LABELS.values())).tolist()
        extra[name] = info

    detection = pd.DataFrame(detection)
    detection.to_csv(out / "detection.csv", index=False)
    pd.concat(areas).to_csv(out / "area.csv", index=False)
    everything = pd.concat(everything)
    everything.to_csv(out / "all_edits.csv", index=False)
    attacks = pd.concat(attacks)
    attacks.to_csv(out / "attacker.csv", index=False)
    (out / "extra.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")

    shown = ["set", "view", "method", "bits", "edits", "photos", "tpr", "tpr_low", "tpr_high", "fpr", "auc",
             "auc_low", "auc_high"]
    print(detection[shown].round(3).to_string(index=False))
    print("\nwith the ambiguous edits:\n" + everything[["set", "edits_used", "method", "edits", "tpr", "fpr",
                                                       "auc"]].round(3).to_string(index=False))
    print(f"\nhardest-of-N:\n{attacks.round(3).to_string(index=False)}")
    print(f"\n{json.dumps(extra, indent=2)}")
    print(f"DONE {time.perf_counter() - start:.1f}s, saved in {out}")


if __name__ == "__main__":
    main()
