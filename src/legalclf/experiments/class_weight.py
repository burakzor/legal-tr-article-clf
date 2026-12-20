"""Class weight experiment: logistic regression and linear SVM with and without balanced class weights.

Usage:
    python -m legalclf.experiments.class_weight --config configs/experiments/class_weight.yaml

One TF-IDF (full articles, fitted on train) is shared by all four variants. For each model and
each class_weight setting, the hyperparameters are grid-searched on dev separately (LR: lr x
weight_decay with early stopping on dev macro-F1; SVM: C), and the selected model is evaluated
once on test.

Outputs in `out_dir`:
  results.csv               one row per variant: selected hyperparameters, dev and test metrics
  per_class.csv             precision / recall / F1 / support of every class, variant x split (dev, test)
  small_classes.csv         the same for the small classes only, test, one row per variant x class
  paired_difference.csv     balanced - none per model: test macro-F1, accuracy and small-class
                            precision / recall, with 95% paired document-bootstrap intervals
  search.csv                every grid point of every variant with its dev macro-F1 and accuracy
  history.csv               per-epoch dev scores of every LR grid point
  fig_overall.png           test macro-F1 (95% interval) and accuracy per variant
  fig_small_classes.png     test precision and recall of the small classes per variant
  fig_search.png            dev macro-F1 over the grid, per model and class_weight
  config.json               config, selected hyperparameters, package versions
  <model>_<class_weight>/   full test report of each selected variant (metrics.json, per_class.csv,
                            confusion matrix, ROC / PR curves, ...; LR also its training curve)
"""
import argparse
import json
import time
from datetime import date
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from legalclf import plots
from legalclf.data import encode_labels, load_splits
from legalclf.evaluation import scores, write_report
from legalclf.features import make_tfidf
from legalclf.models import logistic_regression as logreg
from legalclf.models import svm
from legalclf.preprocessing.build import LABELS, find_repo_root

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PACKAGES = ["numpy", "pandas", "scikit-learn", "scipy", "torch"]
MODEL_NAMES = {"logreg": "Logistic regression", "svm": "Linear SVM"}


def search_logreg(X: dict, y: dict, cw: str, cfg: dict, device: str):
    """Grid search lr x weight_decay on dev; return search rows, epoch history, best row and its dev/test scores."""
    rows, history, best = [], [], None
    for lr in cfg["logreg"]["search"]["lr"]:
        for wd in cfg["logreg"]["search"]["weight_decay"]:
            start = time.time()
            model, hist = logreg.fit(X["train"], y["train"], X["dev"], y["dev"], len(LABELS),
                                     lr=float(lr), weight_decay=float(wd), class_weight=cw, seed=cfg["seed"],
                                     device=device, **cfg["logreg"]["model"])
            i = int(np.argmax([h["dev_macro_f1"] for h in hist]))   # fit() returns the model of this epoch
            row = {"model": "logreg", "class_weight": cw, "lr": lr, "weight_decay": wd,
                   "dev_macro_f1": hist[i]["dev_macro_f1"], "dev_accuracy": hist[i]["dev_accuracy"],
                   "best_epoch": i + 1, "seconds": round(time.time() - start, 1)}
            rows.append(row)
            history += [{"class_weight": cw, "lr": lr, "weight_decay": wd, **h} for h in hist]
            print(f"  LR  {cw:<8} lr={lr:<6} wd={wd:<7} dev macro-F1={row['dev_macro_f1']:.4f}  "
                  f"accuracy={row['dev_accuracy']:.4f}  epoch={row['best_epoch']:>2}  ({row['seconds']}s)")
            if best is None or row["dev_macro_f1"] > best[0]["dev_macro_f1"]:
                best = (row, model)
    row, model = best
    out = {s: logreg.predict_proba(model, X[s], device) for s in ("dev", "test")}
    return rows, history, row, out


def search_svm(X: dict, y: dict, cw: str, cfg: dict):
    """Grid search C on dev; return search rows, best row and its dev/test decision scores."""
    rows, best = [], None
    for C in cfg["svm"]["search"]["C"]:
        start = time.time()
        model = svm.fit(X["train"], y["train"], C=float(C), class_weight=cw, seed=cfg["seed"], **cfg["svm"]["model"])
        dev = scores(y["dev"], svm.predict(model, X["dev"], len(LABELS)), len(LABELS))
        row = {"model": "svm", "class_weight": cw, "C": C, "dev_macro_f1": dev["macro_f1"],
               "dev_accuracy": dev["accuracy"], "n_iter": int(np.max(model.n_iter_)),
               "seconds": round(time.time() - start, 1)}
        rows.append(row)
        print(f"  SVM {cw:<8} C={C:<6} dev macro-F1={row['dev_macro_f1']:.4f}  "
              f"accuracy={row['dev_accuracy']:.4f}  ({row['seconds']}s)")
        if best is None or row["dev_macro_f1"] > best[0]["dev_macro_f1"]:
            best = (row, model)
    row, model = best
    out = {s: svm.decision_scores(model, X[s], len(LABELS)) for s in ("dev", "test")}
    return rows, row, out


def class_table(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(LABELS))), zero_division=0)
    return pd.DataFrame({"class": LABELS, "support": n, "n_predicted": np.bincount(y_pred, minlength=len(LABELS)),
                         "precision": p, "recall": r, "f1": f})


def paired_difference(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, doc_ids: pd.Series,
                      small: list[int], n: int, seed: int) -> list[dict]:
    """a - b for macro-F1, accuracy and small-class precision / recall, on the full test set and on
    document resamples shared by a and b (paired bootstrap)."""
    labels = list(range(len(LABELS)))

    def stats(idx):
        yt, a, b = y_true[idx], pred_a[idx], pred_b[idx]
        out = {"macro_f1": f1_score(yt, a, labels=labels, average="macro", zero_division=0)
               - f1_score(yt, b, labels=labels, average="macro", zero_division=0),
               "accuracy": accuracy_score(yt, a) - accuracy_score(yt, b)}
        pa, ra, _, _ = precision_recall_fscore_support(yt, a, labels=small, zero_division=0)
        pb, rb, _, _ = precision_recall_fscore_support(yt, b, labels=small, zero_division=0)
        for j, c in enumerate(small):
            out[f"precision_{LABELS[c]}"] = pa[j] - pb[j]
            out[f"recall_{LABELS[c]}"] = ra[j] - rb[j]
        return out

    groups = [np.asarray(ix) for ix in pd.Series(np.arange(len(doc_ids))).groupby(doc_ids.values).groups.values()]
    rng = np.random.default_rng(seed)
    boot = pd.DataFrame([stats(np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))]))
                         for _ in range(n)])
    point = stats(np.arange(len(y_true)))
    return [{"metric": m, "difference": point[m], "low": float(boot[m].quantile(0.025)),
             "high": float(boot[m].quantile(0.975)), "share_positive": float((boot[m] > 0).mean())}
            for m in point]


def plot_overall(results: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(results))
    names = [f"{MODEL_NAMES[m]}\n{cw}" for m, cw in zip(results["model"], results["class_weight"])]
    colors = ["#2a6fdb" if cw == "balanced" else "#9aa5b1" for cw in results["class_weight"]]
    yerr = [results["test_macro_f1"] - results["test_macro_f1_low"],
            results["test_macro_f1_high"] - results["test_macro_f1"]]
    axes[0].bar(x, results["test_macro_f1"], color=colors, yerr=yerr, capsize=4)
    axes[0].scatter(x, results["dev_macro_f1"], marker="D", color="black", zorder=3, label="dev (selected)")
    axes[0].set_title("Macro-F1 (test, 95% document bootstrap)")
    axes[0].legend(loc="lower right")
    axes[1].bar(x, results["test_accuracy"], color=colors)
    axes[1].scatter(x, results["dev_accuracy"], marker="D", color="black", zorder=3, label="dev (selected)")
    axes[1].set_title("Accuracy (test)")
    axes[1].legend(loc="lower right")
    for ax, metric in zip(axes, ("test_macro_f1", "test_accuracy")):
        ax.set_xticks(x, names, fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        for xi, v in zip(x, results[metric]):
            ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    fig.suptitle("Balanced vs. unweighted training, full articles")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_small_classes(small: pd.DataFrame, classes: list[str], path: Path) -> None:
    variants = small[["model", "class_weight"]].drop_duplicates().itertuples(index=False)
    variants = list(variants)
    colors = {("logreg", "balanced"): "#2a6fdb", ("logreg", "none"): "#a9c4f5",
              ("svm", "balanced"): "#d9480f", ("svm", "none"): "#f5b99a"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    width = 0.8 / len(variants)
    x = np.arange(len(classes))
    for ax, metric in zip(axes, ("precision", "recall")):
        for i, (m, cw) in enumerate(variants):
            sub = small[(small["model"] == m) & (small["class_weight"] == cw)].set_index("class").loc[classes]
            ax.bar(x + (i - (len(variants) - 1) / 2) * width, sub[metric], width,
                   color=colors.get((m, cw)), label=f"{MODEL_NAMES[m]}, {cw}")
        ax.set_xticks(x, plots.short(classes))
        ax.set_title(f"Test {metric}")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Small classes: precision and recall on test")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_search(search: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    lr = search[search["model"] == "logreg"]
    for (cw, rate), g in lr.groupby(["class_weight", "lr"], sort=False):
        axes[0].plot(np.log10(g["weight_decay"].astype(float).replace(0, 1e-8)), g["dev_macro_f1"], marker="o",
                     linestyle="-" if cw == "balanced" else "--", label=f"{cw}, lr={rate}")
    axes[0].set_xlabel("log10 weight_decay (0 shown at -8)")
    axes[0].set_title("Logistic regression")
    sv = search[search["model"] == "svm"]
    for cw, g in sv.groupby("class_weight", sort=False):
        axes[1].plot(g["C"], g["dev_macro_f1"], marker="o", linestyle="-" if cw == "balanced" else "--", label=cw)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("C")
    axes[1].set_title("Linear SVM")
    for ax in axes:
        ax.set_ylabel("dev macro-F1")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Hyperparameter search on dev, per class_weight setting")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    root = find_repo_root(Path.cwd())
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = root / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    small = [LABELS.index(c) for c in cfg["small_classes"]]

    splits = load_splits(root, cfg["data_version"])
    y = {s: encode_labels(df["label"]).to_numpy() for s, df in splits.items()}
    print(f"device={device}  articles: " + ", ".join(f"{s}={len(df):,}" for s, df in splits.items()))

    vec = make_tfidf(cfg["tfidf"])
    X = {"train": vec.fit_transform(splits["train"]["text"])}
    X["dev"], X["test"] = vec.transform(splits["dev"]["text"]), vec.transform(splits["test"]["text"])
    print(f"TF-IDF features: {X['train'].shape[1]:,}")

    search, history, results, per_class, preds = [], [], [], [], {}
    for model_name in ("logreg", "svm"):
        for cw in cfg["class_weights"]:
            if model_name == "logreg":
                rows, hist, best, out = search_logreg(X, y, cw, cfg, device)
                history += hist
                params = {"lr": best["lr"], "weight_decay": best["weight_decay"], "best_epoch": best["best_epoch"]}
            else:
                rows, best, out = search_svm(X, y, cw, cfg)
                params = {"C": best["C"]}
            search += rows
            variant_dir = out_dir / f"{model_name}_{cw}"
            test = write_report(variant_dir, y["test"], out["test"], LABELS, splits["test"]["doc_id"],
                                probabilistic=model_name == "logreg", bootstrap_n=cfg["bootstrap"]["n"],
                                seed=cfg["seed"], title=f"{MODEL_NAMES[model_name]}, class_weight={cw}, test set")
            if model_name == "logreg":
                curve = pd.DataFrame([h for h in hist if h["lr"] == best["lr"] and h["weight_decay"] == best["weight_decay"]])
                plots.training_curves(curve, variant_dir / "training_curve.png",
                                      f"class_weight={cw}, lr={best['lr']}, weight_decay={best['weight_decay']}")
            for s in ("dev", "test"):
                preds[(model_name, cw, s)] = out[s].argmax(axis=1)
                table = class_table(y[s], preds[(model_name, cw, s)])
                per_class.append(table.assign(model=model_name, class_weight=cw, split=s))
            results.append({"model": model_name, "class_weight": cw, **params,
                            "dev_macro_f1": best["dev_macro_f1"], "dev_accuracy": best["dev_accuracy"],
                            **{f"test_{m}": v for m, v in test.items() if m != "n"}})
            print(f"{MODEL_NAMES[model_name]}, {cw}: selected {params}  test macro-F1={test['macro_f1']:.4f} "
                  f"[{test['macro_f1_low']:.4f}, {test['macro_f1_high']:.4f}]  accuracy={test['accuracy']:.4f}")

    results = pd.DataFrame(results)
    results.to_csv(out_dir / "results.csv", index=False)
    cols = ["model", "class_weight", "split", "class", "support", "n_predicted", "precision", "recall", "f1"]
    per_class = pd.concat(per_class, ignore_index=True)[cols]
    per_class.to_csv(out_dir / "per_class.csv", index=False)
    small_table = per_class[(per_class["split"] == "test") & per_class["class"].isin(cfg["small_classes"])]
    small_table.drop(columns="split").to_csv(out_dir / "small_classes.csv", index=False)
    pd.DataFrame(search).to_csv(out_dir / "search.csv", index=False)
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    diffs = []
    for model_name in ("logreg", "svm"):
        rows = paired_difference(y["test"], preds[(model_name, "balanced", "test")], preds[(model_name, "none", "test")],
                                 splits["test"]["doc_id"], small, cfg["bootstrap"]["n"], cfg["seed"])
        diffs += [{"model": model_name, "comparison": "balanced - none", **r} for r in rows]
    pd.DataFrame(diffs).to_csv(out_dir / "paired_difference.csv", index=False)

    plot_overall(results, out_dir / "fig_overall.png")
    plot_small_classes(small_table, cfg["small_classes"], out_dir / "fig_small_classes.png")
    plot_search(pd.DataFrame(search), out_dir / "fig_search.png")

    record = {"config": cfg, "device": device, "created": date.today().isoformat(),
              "n_features": X["train"].shape[1],
              "selected": results.drop(columns=[c for c in results if c.startswith("test_")]).to_dict("records"),
              "packages": {p: version(p) for p in PACKAGES}}
    (out_dir / "config.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
