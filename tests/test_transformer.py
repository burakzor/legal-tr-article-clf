"""Transformer code on a tiny random BERT and a toy vocabulary: nothing is downloaded."""
import json

import numpy as np
import pytest

pytest.importorskip("transformers")

from transformers import BertConfig, BertForSequenceClassification  # noqa: E402

from legalclf.experiments import transformer as exp  # noqa: E402
from legalclf.models import transformer as tf  # noqa: E402

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "iş", "ış", "##ık", "şart", "sart", "kanun", "madde"]


def tiny_model(n_layers: int = 4, n_classes: int = 3) -> BertForSequenceClassification:
    config = BertConfig(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=n_layers, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=32, num_labels=n_classes)
    return BertForSequenceClassification(config)


@pytest.fixture
def tokenizer(tmp_path):
    (tmp_path / "vocab.txt").write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "BertTokenizer", "do_lower_case": True}), encoding="utf-8")
    return tf.load_tokenizer(str(tmp_path))


def test_normalize_modes():
    text = ["İSTANBUL Işık ŞART"]
    assert tf.normalize(text, "turkish_lower_keep_accents") == ["istanbul ışık şart"]
    assert tf.normalize(text, "lower_keep_accents") == ["i̇stanbul işık şart"]   # "i" + combining dot
    assert tf.normalize(text, "lower_strip_accents") == ["istanbul isık sart"]   # ı has no accent to strip
    with pytest.raises(ValueError):
        tf.normalize(text, "other")


def test_tokenizer_does_not_change_text(tokenizer):
    # the config asks for lowercasing; load_tokenizer must switch it off, so normalize() alone decides
    ids = tf.encode(["Şart ışık"], tokenizer, None, "turkish_lower_keep_accents")[0]
    assert tokenizer.convert_ids_to_tokens(ids) == ["[CLS]", "şart", "ış", "##ık", "[SEP]"]
    ids = tf.encode(["Şart"], tokenizer, None, "lower_strip_accents")[0]
    assert tokenizer.convert_ids_to_tokens(ids) == ["[CLS]", "sart", "[SEP]"]


def test_encode_keeps_first_tokens(tokenizer):
    ids = tf.encode(["kanun madde şart iş"], tokenizer, 4, "turkish_lower_keep_accents")[0]
    assert tokenizer.convert_ids_to_tokens(ids) == ["[CLS]", "kanun", "madde", "[SEP]"]


def trainable_names(model) -> set[str]:
    return {n for n, p in model.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("k", [0, 2, 4])
def test_freeze_levels(k):
    model = tiny_model(n_layers=4)
    n = tf.freeze(model, k)
    names = trainable_names(model)
    assert n == sum(p.numel() for p in model.parameters() if p.requires_grad)
    trained_layers = {int(x.split(".")[3]) for x in names if x.startswith("bert.encoder.layer.")}
    assert trained_layers == set(range(4 - k, 4))
    assert {"classifier.weight", "classifier.bias", "bert.pooler.dense.weight"} <= names
    assert any(x.startswith("bert.embeddings.") for x in names) == (k == 4)


def test_freeze_rejects_bad_level():
    with pytest.raises(ValueError):
        tf.freeze(tiny_model(n_layers=4), 5)


def test_fit_and_predict_proba():
    rng = np.random.default_rng(0)
    ids = [[2, *rng.integers(5, len(VOCAB), size=rng.integers(1, 8)).tolist(), 3] for _ in range(24)]
    y = rng.integers(0, 3, size=24)
    model = tiny_model()
    tf.freeze(model, 4)
    model, history = tf.fit(model, ids, y, ids[:8], y[:8], 3, lr=1e-3, weight_decay=0.01, batch_size=8,
                            max_epochs=2, patience=1, warmup_ratio=0.1, max_grad_norm=1.0, class_weight="balanced",
                            fp16=True, seed=0, device="cpu", pad_id=0, log=lambda *_: None)
    assert list(history[0]) == ["epoch", "train_loss", "dev_macro_f1", "dev_accuracy", "seconds"]
    proba = tf.predict_proba(model, ids, pad_id=0, device="cpu", batch_size=5)
    assert proba.shape == (24, 3)
    assert np.allclose(proba.sum(axis=1), 1, atol=1e-5)
    # length-sorted batching must not change the order of the outputs
    assert np.allclose(proba[3], tf.predict_proba(model, [ids[3]], pad_id=0, device="cpu")[0], atol=1e-5)


CFG = {"seed": 42, "results_dir": "results/transformer", "outputs_dir": "outputs/transformer",
       "models": {"berturk": "x"}, "normalization": "turkish_lower_keep_accents", "max_length": 256,
       "levels": {12: {"lr": [2.0e-5, 3.0e-5, 5.0e-5], "max_epochs": 4}}, "smoke": {"max_epochs": 1}}


def write_point(run, lr, f1):
    d = exp.point_dir(run, lr)
    d.mkdir(parents=True)
    (d / "dev.json").write_text(json.dumps({"lr": lr, "dev_macro_f1": f1}), encoding="utf-8")


def test_resume_skips_done_points_and_restores_backup(tmp_path):
    run = exp.make_run(CFG, tmp_path, "berturk", 12, backup_dir=tmp_path / "drive")
    assert run.name == "berturk_L12" and run.results_dir == tmp_path / "results/transformer/berturk_L12"
    write_point(run, 2e-5, 0.5)
    assert exp.pending(run) == [3e-5, 5e-5]
    exp.backup(run, "search", exp.lr_name(2e-5))
    assert (tmp_path / "drive/berturk_L12/search/lr_2e-05/dev.json").exists()

    fresh = exp.make_run(CFG, tmp_path / "other", "berturk", 12, backup_dir=tmp_path / "drive")
    assert exp.pending(fresh) == [2e-5, 3e-5, 5e-5]
    exp.restore_backup(fresh)                       # new Colab session: points come back from Drive
    assert exp.pending(fresh) == [3e-5, 5e-5]


def test_select_needs_every_point_and_takes_best_dev(tmp_path):
    run = exp.make_run(CFG, tmp_path, "berturk", 12)
    write_point(run, 2e-5, 0.50)
    write_point(run, 3e-5, 0.55)
    with pytest.raises(RuntimeError):
        exp.select(run)
    write_point(run, 5e-5, 0.55)                    # tie: the first in grid order wins
    assert exp.select(run)["lr"] == 3e-5


def test_make_run_requires_tokenizer_settings(tmp_path):
    with pytest.raises(ValueError, match="tokenizer_check"):
        exp.make_run({**CFG, "max_length": None}, tmp_path, "berturk", 12)
