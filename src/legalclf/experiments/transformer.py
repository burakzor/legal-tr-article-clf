"""Fine-tune BERTurk or BERTurk-Legal on articles (Experiment 3; Experiment 1 with --layers 0 or 6).

Usage:
    python -m legalclf.experiments.transformer --config configs/experiments/transformer.yaml \\
        --model berturk --layers 12 [--lr 3.0e-5] [--select-only] [--smoke] [--backup-dir DIR]

One run = one model at one freezing level, named `<model>_L<layers>` (e.g. berturk_L12).
1. Grid: for every learning rate of the level, train on train with early stopping on dev macro-F1.
   Each finished point is saved to `search/lr_<lr>/` (dev.json, history.csv) and, with
   --backup-dir, copied there; points already saved (locally or in the backup) are skipped, so a
   broken Colab session resumes where it stopped. --lr trains that one point only.
2. Selection: the learning rate with the best dev macro-F1. The test set is evaluated once, for
   that model only. Its weights come from the checkpoint kept in `outputs_dir`; if the session was
   lost, that point is trained again with the same seed first (recorded in config.json).

Outputs in `results_dir/<run>/`: results.csv (selected settings, dev and test metrics), search.csv,
history.csv, training_curve.png, scores_dev.parquet and scores_test.parquet (article_id, doc_id,
label and the 7 class probabilities), config.json (settings, package versions, device) and the full
test report (metrics.json, per_class.csv, confusion matrix, ROC / PR curves, ...).
--smoke trains on a few hundred articles for one epoch to check the pipeline and time it; its
outputs go to `outputs_dir/smoke/` and it uses a dev sample in place of test, so test stays unseen.
"""
import argparse
import json
import shutil
import time
from dataclasses import dataclass, field
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from legalclf import plots
from legalclf.data import encode_labels, load_splits
from legalclf.evaluation import scores, write_report
from legalclf.models import transformer as tf
from legalclf.plots import short
from legalclf.preprocessing.build import LABELS, find_repo_root

PACKAGES = ["numpy", "pandas", "scikit-learn", "torch", "transformers", "tokenizers"]
MODEL_TITLES = {"berturk": "BERTurk", "berturk_legal": "BERTurk-Legal"}


@dataclass
class Run:
    cfg: dict
    model_key: str
    layers: int
    results_dir: Path
    ckpt_dir: Path
    backup_dir: Path | None
    smoke: bool
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    @property
    def name(self) -> str:
        return f"{self.model_key}_L{self.layers}"

    @property
    def model_name(self) -> str:
        return self.cfg["models"][self.model_key]

    @property
    def grid(self) -> list[float]:
        lrs = [float(x) for x in self.cfg["levels"][self.layers]["lr"]]
        return lrs[:1] if self.smoke else lrs

    @property
    def max_epochs(self) -> int:
        return self.cfg["smoke"]["max_epochs"] if self.smoke else self.cfg["levels"][self.layers]["max_epochs"]

    @property
    def title(self) -> str:
        return f"{MODEL_TITLES.get(self.model_key, self.model_key)}, top {self.layers} layers trained"


def lr_name(lr: float) -> str:
    return f"lr_{lr:g}"


def make_run(cfg: dict, root: Path, model_key: str, layers: int, smoke: bool = False,
             backup_dir: str | Path | None = None) -> Run:
    if model_key not in cfg["models"]:
        raise ValueError(f"unknown model {model_key!r}; expected one of {list(cfg['models'])}")
    if layers not in cfg["levels"]:
        raise ValueError(f"no grid for {layers} layers; expected one of {list(cfg['levels'])}")
    for key in ("normalization", "max_length"):
        if cfg.get(key) is None:
            raise ValueError(f"`{key}` is not set in the config: run legalclf.experiments.tokenizer_check first")
    name = f"{model_key}_L{layers}"
    results_dir = root / cfg["outputs_dir"] / "smoke" / name if smoke else root / cfg["results_dir"] / name
    backup = None if backup_dir is None or smoke else Path(backup_dir) / name
    return Run(cfg, model_key, layers, results_dir, root / cfg["outputs_dir"] / name, backup, smoke)


def prepare_data(run: Run, root: Path) -> dict:
    """Load the splits, encode labels and tokenize once for the whole grid."""
    cfg = run.cfg
    splits = load_splits(root, cfg["data_version"])
    if run.smoke:   # small samples; a dev sample stands in for test so test is never touched
        dev = splits["dev"].sample(n=min(cfg["smoke"]["dev"], len(splits["dev"])), random_state=cfg["seed"])
        splits = {"train": splits["train"].sample(n=min(cfg["smoke"]["train"], len(splits["train"])),
                                                  random_state=cfg["seed"]),
                  "dev": dev, "test": dev}
    splits = {s: df.reset_index(drop=True) for s, df in splits.items()}
    tokenizer = tf.load_tokenizer(cfg["tokenizer"])
    ids = {s: tf.encode(df["text"].tolist(), tokenizer, cfg["max_length"], cfg["normalization"])
           for s, df in splits.items()}
    y = {s: encode_labels(df["label"]).to_numpy() for s, df in splits.items()}
    truncated = float(np.mean([len(x) >= cfg["max_length"] for x in ids["train"]]))
    print(f"device={run.device}  articles: " + ", ".join(f"{s}={len(df):,}" for s, df in splits.items())
          + f"  train articles at max_length={cfg['max_length']}: {truncated:.1%}")
    return {"splits": splits, "ids": ids, "y": y, "pad_id": tokenizer.pad_token_id, "train_at_max_length": truncated}


# ---------- grid ----------

def point_dir(run: Run, lr: float) -> Path:
    return run.results_dir / "search" / lr_name(lr)


def restore_backup(run: Run) -> None:
    """Copy grid points saved in the backup (e.g. Drive) that are missing locally."""
    if run.backup_dir is None or not (run.backup_dir / "search").exists():
        return
    for src in sorted((run.backup_dir / "search").iterdir()):
        dst = run.results_dir / "search" / src.name
        if (src / "dev.json").exists() and not (dst / "dev.json").exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            print(f"restored {src.name} from {run.backup_dir}")


def backup(run: Run, *parts: str) -> None:
    if run.backup_dir is None:
        return
    src = run.results_dir.joinpath(*parts)
    dst = run.backup_dir.joinpath(*parts)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def done_points(run: Run) -> dict[float, dict]:
    out = {}
    for lr in run.grid:
        f = point_dir(run, lr) / "dev.json"
        if f.exists():
            out[lr] = json.loads(f.read_text(encoding="utf-8"))
    return out


def pending(run: Run, lrs: list[float] | None = None) -> list[float]:
    done = done_points(run)
    return [lr for lr in (lrs or run.grid) if lr not in done]


def train_model(run: Run, data: dict, lr: float):
    cfg, t = run.cfg, run.cfg["training"]
    tf.set_seed(cfg["seed"])                         # same classifier initialization for every point
    model = tf.load_model(run.model_name, LABELS)
    n_trainable = tf.freeze(model, run.layers)
    print(f"  {run.name} lr={lr:g}: {n_trainable:,} trainable parameters")
    model, history = tf.fit(
        model, data["ids"]["train"], data["y"]["train"], data["ids"]["dev"], data["y"]["dev"], len(LABELS),
        lr=lr, weight_decay=float(t["weight_decay"]), batch_size=t["batch_size"], max_epochs=run.max_epochs,
        patience=t["patience"], warmup_ratio=float(t["warmup_ratio"]), max_grad_norm=float(t["max_grad_norm"]),
        class_weight=t["class_weight"], fp16=t["fp16"], seed=cfg["seed"], device=run.device,
        pad_id=data["pad_id"], eval_batch_size=t["eval_batch_size"])
    return model, history, n_trainable


def save_checkpoint(run: Run, model, lr: float, dev_macro_f1: float) -> None:
    best = run.ckpt_dir / "best"
    if best.exists():
        shutil.rmtree(best)
    model.save_pretrained(best)
    (best / "point.json").write_text(json.dumps({"lr": lr, "dev_macro_f1": dev_macro_f1}) + "\n", encoding="utf-8")


def checkpoint_lr(run: Run) -> float | None:
    f = run.ckpt_dir / "best" / "point.json"
    return json.loads(f.read_text(encoding="utf-8"))["lr"] if f.exists() else None


def train_point(run: Run, data: dict, lr: float) -> dict:
    """Train one grid point; save its dev result and history; keep the checkpoint if it is the best so far."""
    start = time.time()
    model, history, n_trainable = train_model(run, data, lr)
    f1s = [h["dev_macro_f1"] for h in history]
    best_i = int(np.argmax(f1s))
    row = {"lr": lr, "dev_macro_f1": f1s[best_i], "dev_accuracy": history[best_i]["dev_accuracy"],
           "best_epoch": best_i + 1, "epochs_run": len(history), "trainable_params": n_trainable,
           "seconds": round(time.time() - start, 1)}
    previous = [d["dev_macro_f1"] for p, d in done_points(run).items() if p != lr]
    if not previous or row["dev_macro_f1"] > max(previous):
        save_checkpoint(run, model, lr, row["dev_macro_f1"])
    out = point_dir(run, lr)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    (out / "dev.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")   # written last = point done
    backup(run, "search", lr_name(lr))
    print(f"  {run.name} lr={lr:g}: best dev macro-F1={row['dev_macro_f1']:.4f} at epoch {row['best_epoch']} "
          f"({row['seconds']}s)")
    del model
    if run.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return row


def train_grid(run: Run, data: dict, lrs: list[float] | None = None) -> None:
    restore_backup(run)
    todo = pending(run, lrs)
    skipped = [lr for lr in (lrs or run.grid) if lr not in todo]
    if skipped:
        print(f"already done, skipped: {', '.join(f'{lr:g}' for lr in skipped)}")
    for lr in todo:
        train_point(run, data, lr)


# ---------- selection and test ----------

def select(run: Run) -> dict:
    """Best grid point by dev macro-F1 (ties: the first in grid order). Every point must be done."""
    done = done_points(run)
    missing = [lr for lr in run.grid if lr not in done]
    if missing:
        raise RuntimeError(f"{run.name}: grid points not trained yet: {', '.join(f'{lr:g}' for lr in missing)}")
    best_lr = max(run.grid, key=lambda lr: (done[lr]["dev_macro_f1"], -run.grid.index(lr)))
    return done[best_lr]


def save_scores(path: Path, df: pd.DataFrame, proba: np.ndarray) -> None:
    out = df[["article_id", "doc_id", "label"]].reset_index(drop=True)
    out[[f"p_{label}" for label in LABELS]] = proba
    out.to_parquet(path, index=False)


def select_and_test(run: Run, data: dict) -> dict:
    """Pick the learning rate on dev, evaluate that model once on test, write every output."""
    restore_backup(run)
    if (run.results_dir / "metrics.json").exists():
        raise RuntimeError(f"{run.results_dir} already has test results; the test set is evaluated once. "
                           "Delete that folder's top-level outputs only if this run must really be redone.")
    best = select(run)
    lr = best["lr"]
    retrained = checkpoint_lr(run) != lr
    if retrained:
        print(f"no checkpoint for lr={lr:g} (session lost?): training it again with the same seed")
        model, _, _ = train_model(run, data, lr)
    else:
        from transformers import AutoModelForSequenceClassification
        model = AutoModelForSequenceClassification.from_pretrained(run.ckpt_dir / "best").to(run.device)

    t = run.cfg["training"]
    proba = {s: tf.predict_proba(model, data["ids"][s], data["pad_id"], run.device, t["eval_batch_size"], t["fp16"])
             for s in ("dev", "test")}
    dev_check = scores(data["y"]["dev"], proba["dev"].argmax(axis=1), len(LABELS))
    out = run.results_dir
    save_scores(out / "scores_dev.parquet", data["splits"]["dev"], proba["dev"])
    save_scores(out / "scores_test.parquet", data["splits"]["test"], proba["test"])
    test = write_report(out, data["y"]["test"], proba["test"], LABELS, data["splits"]["test"]["doc_id"],
                        probabilistic=True, bootstrap_n=run.cfg["bootstrap"]["n"], seed=run.cfg["seed"],
                        title=f"{run.title}, test set")

    search = pd.DataFrame([done_points(run)[x] for x in run.grid])
    search.insert(0, "run", run.name)
    search["selected"] = search["lr"] == lr
    search.to_csv(out / "search.csv", index=False)
    history = pd.concat([pd.read_csv(point_dir(run, x) / "history.csv").assign(lr=x) for x in run.grid],
                        ignore_index=True)
    history.insert(0, "run", run.name)
    history.to_csv(out / "history.csv", index=False)
    plots.training_curves(history[history["lr"] == lr], out / "training_curve.png", f"{run.title}, lr={lr:g}")

    per_class = pd.read_csv(out / "per_class.csv")
    result = {"run": run.name, "model": run.model_key, "model_name": run.model_name, "trainable_layers": run.layers,
              "lr": lr, "best_epoch": best["best_epoch"], "trainable_params": best["trainable_params"],
              "dev_macro_f1": best["dev_macro_f1"], "dev_accuracy": best["dev_accuracy"],
              "dev_macro_f1_selected_model": dev_check["macro_f1"],
              **{f"test_{m}": v for m, v in test.items() if m != "n"},
              **{f"test_f1_{name}": f for name, f in zip(short(LABELS), per_class["f1"])}}
    pd.DataFrame([result]).to_csv(out / "results.csv", index=False)

    record = {"config": run.cfg, "run": run.name, "model_name": run.model_name, "trainable_layers": run.layers,
              "grid": run.grid, "max_epochs": run.max_epochs, "smoke": run.smoke,
              "selected": {"lr": lr, "dev_macro_f1": best["dev_macro_f1"], "best_epoch": best["best_epoch"]},
              "retrained_for_test": retrained, "train_at_max_length": data["train_at_max_length"],
              "device": run.device,
              "gpu": torch.cuda.get_device_name(0) if run.device.startswith("cuda") else None,
              "created": date.today().isoformat(), "packages": {p: version(p) for p in PACKAGES}}
    (out / "config.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    backup(run, ".")
    print(f"{run.name}: selected lr={lr:g} (dev macro-F1={best['dev_macro_f1']:.4f}); "
          f"test macro-F1={test['macro_f1']:.4f} [{test['macro_f1_low']:.4f}, {test['macro_f1_high']:.4f}]  "
          f"accuracy={test['accuracy']:.4f}")
    if abs(dev_check["macro_f1"] - best["dev_macro_f1"]) > 1e-3:
        print(f"note: the evaluated model's dev macro-F1 is {dev_check['macro_f1']:.4f} "
              f"(search: {best['dev_macro_f1']:.4f})")
    return result


def load_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", required=True, help="a key of `models` in the config, e.g. berturk")
    parser.add_argument("--layers", type=int, default=12, help="number of top encoder layers to train (12 = all)")
    parser.add_argument("--lr", type=float, help="train only this grid point (no selection or test)")
    parser.add_argument("--select-only", action="store_true", help="skip training; select on dev and test once")
    parser.add_argument("--smoke", action="store_true", help="tiny pipeline check; writes to outputs_dir/smoke")
    parser.add_argument("--backup-dir", type=Path, help="folder (e.g. on Google Drive) that mirrors grid results")
    args = parser.parse_args()

    root = find_repo_root(Path.cwd())
    cfg = load_config(args.config)
    run = make_run(cfg, root, args.model, args.layers, args.smoke, args.backup_dir)
    if args.smoke and run.results_dir.exists():
        shutil.rmtree(run.results_dir)
    data = prepare_data(run, root)
    if args.lr is not None:
        if args.lr not in run.grid:
            raise ValueError(f"lr {args.lr:g} is not in the grid {run.grid}")
        train_grid(run, data, [args.lr])
        return
    if not args.select_only:
        train_grid(run, data)
    select_and_test(run, data)
    print(f"saved to {run.results_dir}")


if __name__ == "__main__":
    main()
