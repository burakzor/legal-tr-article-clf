"""Tables and figures for Experiments 3 and 1: transformers side by side with the classical models.

Usage:
    python -m legalclf.experiments.compare_transformers --config configs/experiments/compare_transformers.yaml

Reads only saved outputs (results.csv, metrics.json, per_class.csv, confusion_counts.csv of every
run); trains and evaluates nothing, so every number is the one in the run folders. Runs that are not
finished yet are skipped with a message, so this can be rerun as runs come in.

Experiment 1 uses the Experiment 3 transformer with the higher **dev** macro-F1 (the test set is not
used to choose it); the choice is written to experiment1_model.json.

Outputs in `out_dir`:
  table_experiment3.csv        dev and test macro-F1 (95% document-bootstrap interval), accuracy and
                               balanced accuracy: both transformers and the classical models
  table_per_class_f1.csv       test F1 per class, every model
  table_confused_pairs.csv     share of true KAN predicted KHK and back, YÖN <-> CBY, every model
  experiment1_model.json       the transformer chosen for Experiment 1 and why
  table_experiment1.csv        freezing levels of that model: trainable parameters, selected lr, scores
  fig_experiment3.png          test macro-F1 with intervals, every model
  fig_per_class_f1.png         test F1 per class, grouped bars
  fig_confusion_matrices.png   row-normalized test confusion matrices
  fig_experiment1_depth.png    dev and test macro-F1 against the number of trained layers
"""
import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from legalclf.plots import short
from legalclf.preprocessing.build import LABELS, find_repo_root

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Slots 1-3 are the colours of the classical models in the Experiment 2 figures; 4-5 continue the
# same validated categorical palette. Bars also differ by hatch, lines by marker.
STYLE = {
    "Logistic regression": {"color": "#2a78d6", "marker": "o", "hatch": ""},
    "Naive Bayes": {"color": "#eb6834", "marker": "s", "hatch": ""},
    "Linear SVM": {"color": "#1baf7a", "marker": "^", "hatch": ""},
    "BERTurk": {"color": "#f2a600", "marker": "D", "hatch": "//"},
    "BERTurk-Legal": {"color": "#ee7fac", "marker": "v", "hatch": "\\\\"},
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"
PAIRS = [("KANUN", "KANUN_HUKMUNDE_KARARNAME"), ("YONETMELIK", "CUMHURBASKANLIGI_YONETMELIGI")]

plt.rcParams.update({
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "font.size": 10,
    "lines.linewidth": 2, "lines.markersize": 6,
})


def load_report(name: str, report_dir: Path, results_csv: Path, k: str | None, kind: str) -> dict | None:
    """One model's test report and its dev macro-F1; None if the run is not finished."""
    if not (report_dir / "metrics.json").exists():
        print(f"skipped {name}: no {report_dir / 'metrics.json'} yet")
        return None
    results = pd.read_csv(results_csv, dtype={"k": str})
    if k is not None:
        results = results[results["k"] == str(k)]
    row = results.iloc[0]
    counts = pd.read_csv(report_dir / "confusion_counts.csv", index_col=0).loc[LABELS, LABELS]
    return {"name": name, "kind": kind, "dir": report_dir, "row": row,
            "metrics": json.loads((report_dir / "metrics.json").read_text(encoding="utf-8")),
            "per_class": pd.read_csv(report_dir / "per_class.csv").set_index("class").loc[LABELS],
            "counts": counts.to_numpy(dtype=float)}


def table_main(models: list[dict]) -> pd.DataFrame:
    rows = []
    for m in models:
        mt = m["metrics"]
        rows.append({"model": m["name"], "kind": m["kind"], "dev_macro_f1": m["row"]["dev_macro_f1"],
                     "test_macro_f1": mt["macro_f1"], "test_macro_f1_low": mt["macro_f1_low"],
                     "test_macro_f1_high": mt["macro_f1_high"], "test_accuracy": mt["accuracy"],
                     "test_balanced_accuracy": mt["balanced_accuracy"]})
    return pd.DataFrame(rows).round(4)


def table_per_class(models: list[dict]) -> pd.DataFrame:
    out = pd.DataFrame({m["name"]: m["per_class"]["f1"].to_numpy() for m in models}, index=short(LABELS))
    return out.rename_axis("class").reset_index().round(4)


def table_pairs(models: list[dict]) -> pd.DataFrame:
    idx = {label: i for i, label in enumerate(LABELS)}
    names = dict(zip(LABELS, short(LABELS)))
    rows = []
    for m in models:
        norm = m["counts"] / m["counts"].sum(axis=1, keepdims=True)
        row = {"model": m["name"]}
        for a, b in PAIRS:
            row[f"{names[a]} -> {names[b]}"] = norm[idx[a], idx[b]]
            row[f"{names[b]} -> {names[a]}"] = norm[idx[b], idx[a]]
            row[f"F1 {names[a]}"] = m["per_class"].loc[a, "f1"]
            row[f"F1 {names[b]}"] = m["per_class"].loc[b, "f1"]
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def plot_main(models: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(models))[::-1]
    for yi, m in zip(y, models):
        mt, st = m["metrics"], STYLE[m["name"]]
        ax.errorbar(mt["macro_f1"], yi, xerr=[[mt["macro_f1"] - mt["macro_f1_low"]], [mt["macro_f1_high"] - mt["macro_f1"]]],
                    marker=st["marker"], color=st["color"], capsize=4, markersize=8, linewidth=2)
        ax.annotate(f"{mt['macro_f1']:.3f}", (mt["macro_f1_high"], yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [m["name"] for m in models])
    ax.set_xlabel("Test macro-F1 (95% document-bootstrap interval)")
    ax.set_title("Transformers and classical models, full articles, test set", fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_per_class(models: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(LABELS))
    width = 0.8 / len(models)
    for i, m in enumerate(models):
        st = STYLE[m["name"]]
        ax.bar(x + (i - (len(models) - 1) / 2) * width, m["per_class"]["f1"], width * 0.9, color=st["color"],
               hatch=st["hatch"], edgecolor="white", linewidth=0.5, label=m["name"])
    ax.set_xticks(x, short(LABELS))
    ax.set_ylabel("Test F1")
    ax.set_ylim(0, 1)
    ax.set_title("Per-class test F1, full articles", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusions(models: list[dict], path: Path) -> None:
    cols = min(3, len(models))
    rows = int(np.ceil(len(models) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 4.0 * rows), squeeze=False)
    names = short(LABELS)
    for ax in axes.flat[len(models):]:
        ax.axis("off")
    for ax, m in zip(axes.flat, models):
        norm = m["counts"] / m["counts"].sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for a in range(len(LABELS)):
            for b in range(len(LABELS)):
                ax.text(b, a, f"{norm[a, b]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if norm[a, b] > 0.55 else INK)
        ax.set_xticks(range(len(LABELS)), names, fontsize=7, rotation=45)
        ax.set_yticks(range(len(LABELS)), names, fontsize=7)
        ax.set_xlabel("Predicted type", fontsize=8)
        ax.set_ylabel("True type", fontsize=8)
        ax.grid(False)
        ax.set_title(m["name"], fontsize=9)
    fig.suptitle("Test confusion matrices, full articles (rows normalized: diagonal = recall)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_depth(table: pd.DataFrame, model: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    st = STYLE[model]
    yerr = [table["test_macro_f1"] - table["test_macro_f1_low"], table["test_macro_f1_high"] - table["test_macro_f1"]]
    ax.errorbar(table["trainable_layers"], table["test_macro_f1"], yerr=yerr, marker=st["marker"], color=st["color"],
                capsize=4, label="test (95% document-bootstrap interval)")
    ax.plot(table["trainable_layers"], table["dev_macro_f1"], marker=st["marker"], color=MUTED, linestyle=":",
            label="dev (selection)")
    ax.set_xticks(table["trainable_layers"])
    ax.set_xlabel("Top encoder layers trained (of 12; pooler and classifier always trained)")
    ax.set_ylabel("Macro-F1")
    ax.set_title(f"{model}: effect of fine-tuning depth", fontsize=10)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    root = find_repo_root(Path.cwd())
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = root / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = root / cfg["transformer_results_dir"]

    models = []
    for name, c in cfg["classical"].items():
        models.append(load_report(name, root / c["report_dir"], root / c["results_csv"], c.get("k"), "classical"))
    transformers = {}
    for name, key in cfg["transformers"].items():
        d = runs_dir / f"{key}_L12"
        transformers[name] = load_report(name, d, d / "results.csv", None, "transformer")
        models.append(transformers[name])
    models = [m for m in models if m is not None]

    tables = {"table_experiment3.csv": table_main(models), "table_per_class_f1.csv": table_per_class(models),
              "table_confused_pairs.csv": table_pairs(models)}
    for file, table in tables.items():
        table.to_csv(out_dir / file, index=False)
    plot_main(models, out_dir / "fig_experiment3.png")
    plot_per_class(models, out_dir / "fig_per_class_f1.png")
    plot_confusions(models, out_dir / "fig_confusion_matrices.png")
    print(tables["table_experiment3.csv"].to_string(index=False))

    done = {n: m for n, m in transformers.items() if m is not None}
    if len(done) == len(transformers):
        winner = max(done, key=lambda n: done[n]["row"]["dev_macro_f1"])
        key = cfg["transformers"][winner]
        choice = {"model": winner, "key": key, "rule": "higher dev macro-F1 in Experiment 3 (test not used)",
                  "dev_macro_f1": {n: float(m["row"]["dev_macro_f1"]) for n, m in done.items()}}
        (out_dir / "experiment1_model.json").write_text(json.dumps(choice, indent=2) + "\n", encoding="utf-8")
        print(f"Experiment 1 model: {winner} ({key})")
        rows = []
        for layers in cfg["experiment1_levels"]:
            d = runs_dir / f"{key}_L{layers}"
            m = load_report(f"{winner} L{layers}", d, d / "results.csv", None, "transformer")
            if m is not None:
                r = m["row"]
                rows.append({"trainable_layers": layers, "trainable_params": r["trainable_params"], "lr": r["lr"],
                             "best_epoch": r["best_epoch"], "dev_macro_f1": r["dev_macro_f1"],
                             "test_macro_f1": m["metrics"]["macro_f1"], "test_macro_f1_low": m["metrics"]["macro_f1_low"],
                             "test_macro_f1_high": m["metrics"]["macro_f1_high"], "test_accuracy": m["metrics"]["accuracy"]})
        if rows:
            depth = pd.DataFrame(rows).sort_values("trainable_layers")
            depth.round(4).to_csv(out_dir / "table_experiment1.csv", index=False)
            plot_depth(depth, winner, out_dir / "fig_experiment1_depth.png")
            print(depth.round(4).to_string(index=False))
    else:
        print("Experiment 1 tables wait for both Experiment 3 runs")

    record = {"config": cfg, "created": date.today().isoformat()}
    (out_dir / "config.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
