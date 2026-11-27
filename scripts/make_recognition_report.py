"""Final recognition results for issue #23: table (3 losses x 2 metrics) and one combined ROC figure.

Two steps:

  table  Pick one run per loss, then write the final results/tables/recognition_auc.csv.
         Needs only the CSVs in results/tables (no torch, no data): runs on any laptop.
  roc    Draw one ROC figure with the three chosen models (plot_style.py). Use
         --include-mask to add the deployed triplet_v4_mask checkpoint as a fourth curve.
         Re-embeds verification_pairs_val.txt, so it needs the weights, the data and torch
         (run it in Colab, like evaluate.py).

Which run represents each loss
    The run with the best DEV-pair AUC (dev_auc_cosine in experiments.csv), because
    verification_pairs_val.txt is only for the final numbers, never for choosing a model.
    Softmax has a single run. Use --triplet-run / --arcface-run / --softmax-run to override.
    Runs that have no row on verification_pairs_val.txt (failed or dev-only runs) are ignored.

The original, append-only table is kept as recognition_auc_all_runs.csv (every run, and the
informational euclidean_raw rows). The final recognition_auc.csv has 6 rows: the first 11
columns are the same as evaluate.py writes, followed by `loss`, `class_acc_val`, `class_acc_test`.
Classification accuracy exists only for Softmax; Triplet and ArcFace are verification models
(no validation accuracy was measured for ArcFace's classifier).

Examples (repo root):
    python scripts/make_recognition_report.py table
    python scripts/make_recognition_report.py table --triplet-run triplet_v4_mask
    python scripts/make_recognition_report.py roc --weights-dir weights/recognition \\
        --data-root data/raw/face_kaggle --pairs data/raw/face_kaggle/verification_pairs_val.txt \\
        --table results/tables/TV1/recognition_auc.csv --figure-dir results/figures/TV1 --include-mask
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

PAIRS_FILE = "verification_pairs_val.txt"
FAMILIES = [("Softmax", "softmax"), ("Triplet", "triplet"), ("ArcFace", "arcface")]
METRICS = ("cosine", "euclidean")  # euclidean_raw is informational and stays in the all-runs file
BASE_FIELDS = ["model", "pairs_file", "n_pairs", "metric", "auc", "eer", "tpr_at_fpr1",
               "thr_eer", "thr_fpr1", "input_size", "weights"]
FINAL_FIELDS = BASE_FIELDS + ["loss", "class_acc_val", "class_acc_test"]


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _dev_scores(experiments: list[dict]) -> dict[str, float]:
    """Best dev-pair AUC per run name, from experiments.csv."""
    dev: dict[str, float] = {}
    for r in experiments:
        if r.get("metric_name") == "dev_auc_cosine":
            dev[r["run_name"]] = max(dev.get(r["run_name"], float("-inf")), float(r["metric_value"]))
    return dev


def _softmax_accuracy(experiments: list[dict]) -> tuple[str, str]:
    for r in experiments:
        if r.get("run_name") == "softmax" and r.get("metric_name") == "val_acc":
            test = re.search(r"test_acc=([0-9.]+)", r.get("notes", ""))
            return r["metric_value"], test.group(1) if test else ""
    return "", ""


def _load_all_runs(tables: Path) -> list[dict]:
    src, all_runs = tables / "recognition_auc.csv", tables / "recognition_auc_all_runs.csv"
    if not all_runs.exists():
        if not src.exists():
            raise SystemExit(f"{src} not found. Run from the repo root or pass --results-dir.")
        shutil.copy2(src, all_runs)  # keep the full append-only log before the file is replaced
        print(f"Saved the full log as {all_runs}")
    saved = _read(all_runs)
    if src.exists():
        # Evaluations append new runs to recognition_auc.csv. Merge those rows into
        # the append-only log without duplicating rows already saved there.
        key_fields = ("model", "pairs_file", "n_pairs", "metric", "auc", "eer",
                      "tpr_at_fpr1", "thr_eer", "thr_fpr1", "input_size", "weights")
        saved_keys = {tuple(r.get(k, "") for k in key_fields) for r in saved}
        added = []
        for r in _read(src):
            key = tuple(r.get(k, "") for k in key_fields)
            if key not in saved_keys:
                saved.append(r)
                saved_keys.add(key)
                added.append(r)
        if added:
            with open(all_runs, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(saved[0].keys()))
                w.writeheader()
                w.writerows(saved)
            print(f"Added {len(added)} newly evaluated row(s) to {all_runs}")
    return saved


def cmd_table(args) -> None:
    tables = Path(args.results_dir) / "tables"
    rows = [r for r in _load_all_runs(tables) if r["pairs_file"] == PAIRS_FILE]
    experiments_path = tables / "experiments.csv"
    dev = _dev_scores(_read(experiments_path)) if experiments_path.exists() else {}
    overrides = {"Softmax": args.softmax_run, "Triplet": args.triplet_run, "ArcFace": args.arcface_run}

    chosen: dict[str, str] = {}
    print("Run selection (best dev-pair AUC per loss; the verification AUC is shown but not used to choose):")
    for label, prefix in FAMILIES:
        cands = sorted({r["model"] for r in rows if r["model"].startswith(prefix)})
        if not cands:
            raise SystemExit(f"No {label} run with rows on {PAIRS_FILE}.")
        pick = overrides[label] or max(cands, key=lambda n: dev.get(n, float("-inf")))
        if pick not in cands:
            raise SystemExit(f"{pick!r} is not one of the {label} runs: {cands}")
        chosen[label] = pick
        for name in cands:
            cos = next(r for r in rows if r["model"] == name and r["metric"] == "cosine")
            d = f"{dev[name]:.4f}" if name in dev else "  n/a "
            tag = "  <- chosen" + (" (override)" if overrides[label] else "") if name == pick else ""
            print(f"  {label:8s} {name:12s} dev AUC {d}   verification AUC {float(cos['auc']):.4f}{tag}")

    acc_val, acc_test = _softmax_accuracy(_read(experiments_path)) if experiments_path.exists() else ("", "")
    final = []
    for label, _ in FAMILIES:
        for metric in METRICS:
            matches = [r for r in rows if r["model"] == chosen[label] and r["metric"] == metric]
            if not matches:
                raise SystemExit(f"No {metric} row for {chosen[label]}.")
            r = {k: matches[-1][k] for k in BASE_FIELDS}
            r["loss"] = label
            r["class_acc_val"], r["class_acc_test"] = (acc_val, acc_test) if label == "Softmax" else ("", "")
            final.append(r)

    out = tables / "recognition_auc.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FINAL_FIELDS)
        w.writeheader()
        w.writerows(final)

    print(f"\nWrote {out}")
    print(f"{'loss':8s} {'run':12s} {'metric':10s} {'AUC':>7s} {'EER':>7s} {'TPR@FPR1%':>10s} {'thr@FPR1%':>10s} {'acc val/test':>14s}")
    for r in final:
        acc = f"{r['class_acc_val']}/{r['class_acc_test']}" if r["class_acc_val"] else "-"
        print(f"{r['loss']:8s} {r['model']:12s} {r['metric']:10s} {float(r['auc']):7.4f} {float(r['eer']):7.4f} "
              f"{float(r['tpr_at_fpr1']):10.4f} {float(r['thr_fpr1']):10.4f} {acc:>14s}")


def cmd_roc(args) -> None:
    import numpy as np  # noqa: F401  (kept for clarity: arrays come from evaluate helpers)
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from smartattend.common.config import load_config
    from smartattend.common.plot_style import apply_style, plot_roc, save_fig
    from smartattend.recognition.dataset import index_pairs, read_pairs
    from smartattend.recognition.evaluate import embed_images, load_embedder, score_views, verification_metrics

    results = Path(args.results_dir)
    table_path = Path(args.table) if args.table else results / "tables" / "recognition_auc.csv"
    final = [r for r in _read(table_path) if r.get("metric") == "cosine"]
    if not final or "loss" not in final[0]:
        raise SystemExit(f"{table_path} must contain the final recognition table with a `loss` column.")

    selected = []
    for loss, label in (("Softmax", "Softmax"), ("Triplet", None), ("ArcFace", "ArcFace")):
        matches = [r for r in final if r.get("loss") == loss]
        if len(matches) != 1:
            raise SystemExit(f"Expected one cosine row for loss {loss!r} in {table_path}; found {len(matches)}.")
        r = matches[0]
        model_name = r["model"]
        curve_label = label or ("Triplet v4" if model_name == "triplet_v4" else f"Triplet ({model_name})")
        selected.append((r, curve_label))

    if args.include_mask:
        masked = [r for r in final if r.get("model") == "triplet_v4_mask"]
        if len(masked) != 1:
            raise SystemExit(f"--include-mask requires one triplet_v4_mask cosine row in {table_path}.")
        selected.append((masked[0], "Triplet v4 + mask"))

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unique, idx_a, idx_b, labels = index_pairs(read_pairs(args.pairs, args.data_root))

    curves = {}
    for r, curve_label in selected:
        model, input_size, _ = load_embedder(Path(args.weights_dir) / r["weights"], device, cfg["recognition"], False)
        emb = embed_images(model, unique, input_size, device, 256, args.workers)
        stats, (fpr, tpr) = verification_metrics(labels, score_views(emb[idx_a], emb[idx_b])["cosine"])
        if abs(stats["auc"] - float(r["auc"])) > 5e-4:
            print(f"WARNING: {curve_label} AUC {stats['auc']:.5f} differs from the table ({r['auc']}). Check the weights file.")
        curves[curve_label] = (fpr, tpr, stats["auc"])
        print(f"{curve_label:16s} {r['model']:16s} AUC {stats['auc']:.4f}  TPR@FPR1% {stats['tpr_at_fpr1']:.4f}")

    apply_style()
    fig, ax = plot_roc(curves, title="ROC on verification_pairs_val (cosine)")
    # A guide line marks the low-FPR operating region, where the model curves are close together.
    ax.axvline(0.01, color="#8a8984", linestyle=":", linewidth=1.2, label="FPR = 1%")
    ax.legend(loc="lower right")
    figure_dir = Path(args.figure_dir) if args.figure_dir else results / "figures"
    out = save_fig(fig, "roc_recognition", root=figure_dir)
    print(f"Saved {out}  (euclidean on unit vectors gives the same curve)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("table", help="write the final 6-row recognition_auc.csv")
    t.add_argument("--results-dir", default="results")
    for label, _ in FAMILIES:
        t.add_argument(f"--{label.lower()}-run", default=None, help=f"force the {label} run instead of best dev AUC")
    t.set_defaults(func=cmd_table)

    r = sub.add_parser("roc", help="draw results/figures/roc_recognition.png (needs torch, weights, data)")
    r.add_argument("--results-dir", default="results")
    r.add_argument("--table", default=None, help="recognition CSV to plot (defaults to results/tables/recognition_auc.csv)")
    r.add_argument("--figure-dir", default=None, help="output folder (defaults to results/figures)")
    r.add_argument("--weights-dir", required=True, help="folder holding the *_best.pth (and .json) files")
    r.add_argument("--data-root", required=True)
    r.add_argument("--pairs", required=True, help="verification_pairs_val.txt")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--include-mask", action="store_true", help="add the triplet_v4_mask curve as a fourth model")
    r.set_defaults(func=cmd_roc)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()