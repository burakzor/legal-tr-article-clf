"""Choose the text normalization and the maximum token length for the transformers (no training, no GPU).

Usage:
    python -m legalclf.experiments.tokenizer_check --config configs/experiments/transformer.yaml

Downloads only the tokenizer files (a few MB), not the model weights.
1. Normalization: a random sample of train articles (seed) is tokenized with each normalization.
   For each: number of [UNK] tokens, and tokens per word (how much words are split). Lower is better
   on both: the text then matches the vocabulary the model was pretrained with. Recommended: the
   fewest [UNK] tokens, ties broken by tokens per word. ([UNK] is counted, not taken as a share of
   tokens: the share would favour a normalization that splits words into more pieces.)
2. Length: every train article is tokenized with the recommended normalization (with [CLS] and
   [SEP], no truncation). Reported: length percentiles and the share of train articles that fit in
   each candidate length, for all articles and per label. No length is recommended: max_length is a
   trade-off between truncation and training time, chosen by hand in the config.
Outputs in `results_dir/tokenizer_check/`: normalization.csv, token_lengths.csv (all articles and per
label), recommendation.json. The normalization is copied into the config by hand.
"""
import argparse
import json
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from legalclf.data import load_splits
from legalclf.models import transformer as tf
from legalclf.preprocessing.build import LABELS, find_repo_root

PACKAGES = ["transformers", "tokenizers"]
PERCENTILES = [50, 75, 85, 90, 95, 99]


def normalization_table(texts: list[str], tokenizer) -> pd.DataFrame:
    words = sum(len(t.split()) for t in texts)
    rows = []
    for mode in tf.NORMALIZATIONS:
        ids = tokenizer(tf.normalize(texts, mode), add_special_tokens=False)["input_ids"]
        flat = np.concatenate([np.asarray(x) for x in ids])
        n_unk = int((flat == tokenizer.unk_token_id).sum())
        rows.append({"normalization": mode, "articles": len(texts), "words": words, "tokens": len(flat),
                     "unk_tokens": n_unk, "unk_share": n_unk / len(flat), "tokens_per_word": len(flat) / words,
                     "articles_with_unk": int(sum((np.asarray(x) == tokenizer.unk_token_id).any() for x in ids))})
    return pd.DataFrame(rows)


def length_row(scope: str, lengths: np.ndarray, candidates: list[int]) -> dict:
    row = {"scope": scope, "articles": len(lengths), "mean": float(lengths.mean())}
    row.update({f"p{p}": float(np.percentile(lengths, p)) for p in PERCENTILES})
    row.update({f"share_fit_{L}": float((lengths <= L).mean()) for L in candidates})
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    from transformers.utils import logging
    logging.set_verbosity_error()      # no "sequence longer than 512" warnings: we measure untruncated lengths

    root = find_repo_root(Path.cwd())
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    check = cfg["tokenizer_check"]
    out_dir = root / cfg["results_dir"] / "tokenizer_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    train = load_splits(root, cfg["data_version"])["train"]
    tokenizer = tf.load_tokenizer(cfg["tokenizer"])
    sample = train.sample(n=min(check["sample"], len(train)), random_state=cfg["seed"])["text"].tolist()

    norm = normalization_table(sample, tokenizer)
    norm.to_csv(out_dir / "normalization.csv", index=False)
    best = norm.sort_values(["unk_tokens", "tokens_per_word"], kind="stable").iloc[0]["normalization"]
    print(norm.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"recommended normalization: {best}\n")

    lengths = np.array([len(x) for x in tf.encode(train["text"].tolist(), tokenizer, None, best)])
    candidates = sorted(check["lengths"])
    rows = [length_row("all", lengths, candidates)]
    rows += [length_row(label, lengths[(train["label"] == label).to_numpy()], candidates) for label in LABELS]
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "token_lengths.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    fits = {L: float((lengths <= L).mean()) for L in candidates}
    print(f"\nshare of train articles that fit: {', '.join(f'{L} tokens: {s:.1%}' for L, s in fits.items())}")

    record = {"normalization": best, "share_fit": fits,
              "sample": len(sample), "seed": cfg["seed"], "tokenizer": cfg["tokenizer"],
              "created": date.today().isoformat(), "packages": {p: version(p) for p in PACKAGES}}
    (out_dir / "recommendation.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"saved to {out_dir}\nset `normalization: {best}` in {args.config}; choose `max_length` by hand")


if __name__ == "__main__":
    main()
