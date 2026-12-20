# legal-tr-article-clf

CS464 (Bilkent) Group 22 term project: predicting the type of a Turkish legislation (Law, Decree-Law, Presidential Decree, Bylaw, Presidential Regulation, Regulation, Communiqué) from a single article, using the TurkCanon task of TurkishLegalBench.

## Setup
Requires Python 3.10 or newer.

```bash
git clone git@github.com:burakzor/legal-tr-article-clf.git
cd legal-tr-article-clf
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

- `pip install -e` installs the project's own code (`src/legalclf/`) in editable mode, so `import legalclf` works from notebooks and scripts and code changes need no reinstall.
- `[dev]` adds Jupyter and pytest.
- For the transformer experiments, install `pip install -e ".[dev,transformer]"` instead. `[transformer]` adds Hugging Face `transformers`.
- Dependency versions are pinned in `pyproject.toml`.

## Data
- **The processed dataset is in the repo:** `data/processed/v1/` (train / dev / test parquet files). You can start working with it right away:
  ```python
  import pandas as pd
  train = pd.read_parquet("data/processed/v1/train.parquet")
  ```
- **The raw data is not in the repo.** It is only needed to rebuild the dataset.
- **Read [`data/README.md`](data/README.md) before using the data.** It covers columns, class counts, processing rules, the rules for using dev and test, and known limitations.

## Transformer experiments
Experiment 3 compares BERTurk (`dbmdz/bert-base-turkish-128k-uncased`) and BERTurk-Legal, both with all layers fine-tuned. Experiment 1 freezes layers of the Experiment 3 model with the higher dev macro-F1. Every run reads its settings from one file, `configs/experiments/transformer.yaml`. Only the model and the number of trained layers change between runs.

**1. Tokenizer check (local, no GPU).** Measures which lowercasing fits the vocabulary best, and how many articles fit in 256 and 512 tokens. It downloads only the tokenizer files. Its results set `normalization` and `max_length` in the config; training does not start while they are empty.
```bash
python -m legalclf.experiments.tokenizer_check --config configs/experiments/transformer.yaml
```

**2. Fine-tuning (Colab, T4 GPU).** Open `notebooks/02_transformer_finetune.ipynb` in Colab, then:
- Set `MODEL` and `LAYERS` in its first code cell.
- Run all cells. Run once with `SMOKE = True` first: it checks the pipeline and estimates the time.
- The notebook clones this repo from GitHub, so push code and config changes first.
- Finished learning rates are copied to Google Drive. After a disconnect, run the notebook again: finished points are skipped.
- At the end the notebook downloads `<run>.zip`. Unzip it into `results/transformer/`.

| Run | `MODEL` | `LAYERS` |
|---|---|---|
| Experiment 3 | `berturk`, `berturk_legal` | `12` |
| Experiment 1 | the Experiment 3 model with the higher dev macro-F1 | `6`, `0` |

The same run as a script, on any machine with a GPU:
```bash
python -m legalclf.experiments.transformer --config configs/experiments/transformer.yaml --model berturk --layers 12
```
- `--smoke`: quick pipeline check. Its outputs go to `outputs/`, and a dev sample stands in for test.
- `--lr 3.0e-5`: trains one learning rate only.
- `--select-only`: skips training, picks the learning rate on dev and evaluates it once on test.
- `--backup-dir DIR`: mirrors finished learning rates to `DIR` and resumes from it.

The learning rate is chosen on dev only. Test is evaluated once per run; a second evaluation is refused.

**3. Comparison (local).** Builds the tables and figures from the saved run folders and the classical models' results; it trains nothing. Runs that are not finished yet are skipped, so it can be rerun as results come in. It also writes which model Experiment 1 uses.
```bash
python -m legalclf.experiments.compare_transformers --config configs/experiments/compare_transformers.yaml
```

Outputs: `results/transformer/<model>_L<layers>/` for each run, e.g. `berturk_L12`, and `results/transformer/comparison/`. Checkpoints stay in `outputs/transformer/`, which is not in git.

## Class weight experiment
Logistic regression and linear SVM on TF-IDF of full articles, each trained with balanced class weights and without class weights. All four variants share one TF-IDF fitted on train. The hyperparameters of each variant are selected on dev separately (LR: `lr` × `weight_decay`, SVM: `C`), and each selected variant is evaluated once on test.
```bash
python -m legalclf.experiments.class_weight --config configs/experiments/class_weight.yaml
```
Outputs in `results/class_weight/`:
- `results.csv`: selected hyperparameters, dev and test macro-F1 and accuracy, and every other test metric of each variant.
- `small_classes.csv`: test precision and recall of `TUZUK`, `KANUN_HUKMUNDE_KARARNAME` and `CUMHURBASKANLIGI_KARARNAMESI`.
- `per_class.csv`: precision, recall and F1 of every class on dev and test.
- `paired_difference.csv`: balanced minus unweighted, per model, with 95% paired document-bootstrap intervals.
- `search.csv`: the full search on dev.
- Figures `fig_overall.png`, `fig_small_classes.png`, `fig_search.png`, and the full test report of each variant in `<model>_<class_weight>/`.

## Repository layout
```
configs/        settings files (YAML); preprocessing/v1.yaml builds data/processed/v1
data/           dataset card, raw data (not in git), processed versions
notebooks/      01_data_exploration is the raw-data review; 02_transformer_finetune runs the transformers on Colab
results/        saved results of every experiment (metrics, tables, figures)
outputs/        large or temporary outputs such as checkpoints (not in git)
src/legalclf/   project code; preprocessing/ turns raw documents into the article dataset,
                models/ and experiments/ hold the models and the experiment scripts
tests/          pytest tests; fixtures/ holds small synthetic documents
```
