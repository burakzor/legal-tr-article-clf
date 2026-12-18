"""Fine-tuning a pretrained BERT encoder for article classification (Experiments 1 and 3).

Same shape as `logistic_regression.py`: `fit` trains with early stopping on dev macro-F1 and
returns the model at its best epoch plus a per-epoch history with the same columns.

Text normalization is done here, before the tokenizer, and the tokenizer is loaded with its own
lowercasing and accent stripping switched off. So the input the model sees depends only on
`normalize(texts, mode)`, not on tokenizer defaults or library versions. Modes:
  lower_strip_accents          Python lower(), then accents removed (ş -> s, ğ -> g), as the
                               Hugging Face uncased BERT tokenizer does by default
  lower_keep_accents           Python lower() only ("İ" -> "i" + combining dot)
  turkish_lower_keep_accents   Turkish lowercasing ("İ" -> "i", "I" -> "ı"), accents kept

Freezing (Experiment 1): `trainable_layers` = how many of the top encoder layers are trained.
The pooler and the classifier are always trained; the embeddings only when every layer is.
"""
import random
import time
import unicodedata

import numpy as np
import torch
import torch.nn as nn

from legalclf.classical.common import turkish_lower
from legalclf.evaluation import scores
from legalclf.models.logistic_regression import class_weights

NORMALIZATIONS = ("lower_strip_accents", "lower_keep_accents", "turkish_lower_keep_accents")
NO_DECAY = ("bias", "LayerNorm.weight", "LayerNorm.bias")   # not weight-decayed, as in BERT


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def strip_accents(text: str) -> str:
    """Same rule as the BERT tokenizer: decompose (NFD) and drop non-spacing marks."""
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def normalize(texts: list[str], mode: str) -> list[str]:
    if mode == "lower_strip_accents":
        return [strip_accents(t.lower()) for t in texts]
    if mode == "lower_keep_accents":
        return [t.lower() for t in texts]
    if mode == "turkish_lower_keep_accents":
        return [turkish_lower(t) for t in texts]
    raise ValueError(f"unknown normalization {mode!r}; expected one of {NORMALIZATIONS}")


def load_tokenizer(name: str):
    """Tokenizer that only splits text into vocabulary pieces: no lowercasing, no accent stripping."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, do_lower_case=False, strip_accents=False)
    probe = "İŞ Işık ÇĞÜÖ"
    normalizer = getattr(getattr(tokenizer, "backend_tokenizer", None), "normalizer", None)
    if normalizer is not None and normalizer.normalize_str(probe) != probe:
        raise RuntimeError(f"tokenizer {name} still changes the text: {normalizer.normalize_str(probe)!r}")
    return tokenizer


def encode(texts: list[str], tokenizer, max_length: int | None, mode: str) -> list[list[int]]:
    """Normalize, then token ids with [CLS] and [SEP]; longer texts keep their first tokens."""
    enc = tokenizer(normalize(texts, mode), truncation=max_length is not None, max_length=max_length)
    return enc["input_ids"]


def load_model(name: str, labels: list[str]):
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=len(labels), id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)})


def freeze(model: nn.Module, trainable_layers: int) -> int:
    """Train only the top `trainable_layers` encoder layers plus pooler and classifier.

    All layers trainable means full fine-tuning (embeddings included). Returns the number of
    trainable parameters.
    """
    base = model.base_model
    layers = base.encoder.layer
    n = len(layers)
    if not 0 <= trainable_layers <= n:
        raise ValueError(f"trainable_layers must be in [0, {n}], got {trainable_layers}")
    if trainable_layers == n:
        for p in model.parameters():
            p.requires_grad = True
    else:
        for p in base.parameters():
            p.requires_grad = False
        for layer in layers[n - trainable_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
        if getattr(base, "pooler", None) is not None:
            for p in base.pooler.parameters():
                p.requires_grad = True
        prefix = model.base_model_prefix + "."
        for name, p in model.named_parameters():
            if not name.startswith(prefix):       # the classification head
                p.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def pad_batch(ids: list[list[int]], pad_id: int, device: str) -> dict[str, torch.Tensor]:
    width = max(len(x) for x in ids)
    input_ids = torch.full((len(ids), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids), width), dtype=torch.long)
    for i, x in enumerate(ids):
        input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        mask[i, :len(x)] = 1
    return {"input_ids": input_ids.to(device), "attention_mask": mask.to(device)}


def _autocast(device: str, fp16: bool):
    enabled = fp16 and device.startswith("cuda")
    return torch.autocast(device_type="cuda" if enabled else "cpu", dtype=torch.float16, enabled=enabled)


@torch.no_grad()
def predict_proba(model: nn.Module, ids: list[list[int]], pad_id: int, device: str, batch_size: int = 128,
                  fp16: bool = False) -> np.ndarray:
    """Class probabilities, in the input order. Batches are length-sorted to waste less padding."""
    model.eval()
    order = np.argsort([len(x) for x in ids], kind="stable")
    out = np.zeros((len(ids), model.config.num_labels), dtype=np.float32)
    for start in range(0, len(ids), batch_size):
        idx = order[start:start + batch_size]
        with _autocast(device, fp16):
            logits = model(**pad_batch([ids[i] for i in idx], pad_id, device)).logits
        out[idx] = torch.softmax(logits.float(), dim=1).cpu().numpy()
    return out


def fit(model: nn.Module, train_ids: list[list[int]], y_train: np.ndarray, dev_ids: list[list[int]],
        y_dev: np.ndarray, n_classes: int, lr: float, weight_decay: float, batch_size: int, max_epochs: int,
        patience: int, warmup_ratio: float, max_grad_norm: float, class_weight: str, fp16: bool, seed: int,
        device: str, pad_id: int, eval_batch_size: int = 128, log=print) -> tuple[nn.Module, list[dict]]:
    """AdamW with linear warmup and decay; return the model at the epoch with the best dev macro-F1.

    Only parameters left trainable by `freeze` are optimized. The schedule spans `max_epochs`, so an
    early stop ends training before the learning rate reaches zero.
    """
    from transformers import get_linear_schedule_with_warmup

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device)
    w = class_weights(y_train, n_classes, class_weight)
    loss_fn = nn.CrossEntropyLoss(weight=None if w is None else torch.tensor(w, dtype=torch.float32, device=device))
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": [p for n, p in trainable if not n.endswith(NO_DECAY)], "weight_decay": weight_decay},
        {"params": [p for n, p in trainable if n.endswith(NO_DECAY)], "weight_decay": 0.0},
    ], lr=lr)
    steps_per_epoch = int(np.ceil(len(train_ids) / batch_size))
    total = steps_per_epoch * max_epochs
    sched = get_linear_schedule_with_warmup(opt, int(warmup_ratio * total), total)
    use_scaler = fp16 and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    y_train_t = torch.tensor(y_train, dtype=torch.long)

    best_f1, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, max_epochs + 1):
        start = time.time()
        model.train()
        total_loss = 0.0
        perm = rng.permutation(len(train_ids))
        for step in range(steps_per_epoch):
            b = perm[step * batch_size:(step + 1) * batch_size]
            batch = pad_batch([train_ids[i] for i in b], pad_id, device)
            opt.zero_grad(set_to_none=True)
            with _autocast(device, fp16):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y_train_t[b].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable], max_grad_norm)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total_loss += loss.item() * len(b)
            if (step + 1) % 200 == 0:
                log(f"    epoch {epoch} step {step + 1}/{steps_per_epoch}  loss={total_loss / ((step + 1) * batch_size):.4f}")

        proba = predict_proba(model, dev_ids, pad_id, device, eval_batch_size, fp16)
        dev = scores(y_dev, proba.argmax(axis=1), n_classes)
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_ids),
                        "dev_macro_f1": dev["macro_f1"], "dev_accuracy": dev["accuracy"],
                        "seconds": round(time.time() - start, 1)})
        log(f"    epoch {epoch}: train loss={history[-1]['train_loss']:.4f}  dev macro-F1={dev['macro_f1']:.4f}  "
            f"accuracy={dev['accuracy']:.4f}  ({history[-1]['seconds']}s)")
        if dev["macro_f1"] > best_f1:
            best_f1, bad = dev["macro_f1"], 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    return model, history
