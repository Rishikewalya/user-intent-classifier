# Task 2: User Intent Classifier (query router for video retrieval)

Classifies a text query into the retrieval scope it needs, so the router can pick the right index:

| Class | Meaning | Index used |
|---|---|---|
| `whole_video` | summary, theme, overall verdict of one video | video-level summaries |
| `frame` | one visible moment: text, color, object, number | frame / image index |
| `clip` | action, event, ordering or counting over time | chunk / temporal index |
| `multi_video` | search or compare across many videos | corpus-level index |
| `fallback` | classifier not confident | slower LLM classifier (logged for retraining) |

## Run it

From the repo root (Python 3.9, CPU only):

```bash
pip install -r requirements.txt
python src/main.py data        # build + merge datasets (VideoMME CSVs are committed, no download needed)
python src/main.py train       # grouped 5-fold CV, saves models/ and thresholds
python src/main.py evaluate    # one-shot held-out evaluation, writes results/
python src/main.py demo        # classify a few sample queries
python -m pytest -q            # 9 tests
```

Optional API (not in `run.yaml` because it never exits):

```bash
uvicorn src.serve:app --port 8000
curl -X POST localhost:8000/route -H "Content-Type: application/json" -d '{"text": "How many goals are scored in the second half?"}'
```

The first `train` downloads the all-MiniLM-L6-v2 encoder (about 90 MB). If that fails, `train` and `evaluate` skip `minilm_lr` and continue with the TF-IDF models.

## Results

5-fold grouped cross-validation on 395 training queries (mean, std in brackets):

| Model | Accuracy | Macro-F1 | Routing cost |
|---|---|---|---|
| tfidf_lr | 0.783 (0.048) | 0.769 | 0.547 |
| tfidf_cues_lr | 0.757 (0.062) | 0.770 | 0.611 |
| tfidf_clean_cues_lr | 0.760 (0.040) | 0.771 | 0.603 |
| minilm_lr | 0.798 (0.043) | 0.792 | 0.468 |

Held-out set (100 queries, 25 per class, evaluated once):

| Model | Acc | Macro-F1 | Cost | Coverage / acc at threshold | p95 latency | Size |
|---|---|---|---|---|---|---|
| tfidf_lr | 0.86 | 0.859 | 0.52 | 0.60 / 0.983 | 0.99 ms | 0.7 MB |
| tfidf_cues_lr | 0.89 | 0.894 | 0.45 | 0.66 / 0.985 | 1.08 ms | 0.7 MB |
| tfidf_clean_cues_lr | 0.89 | 0.894 | 0.45 | 0.70 / 0.986 | 1.12 ms | 0.7 MB |
| minilm_lr | 0.89 | 0.890 | 0.30 | 0.76 / 0.987 | 4.95 ms | about 90 MB |

Routing cost is the mean entry of the cost matrix in `src/config.py` (0 = correct, up to 5). Latency is single-query CPU inference. MiniLM size includes an approximate 90 MB for the encoder.

Default served model: `tfidf_clean_cues_lr` (same accuracy band as the others, about 5x faster and about 130x smaller than MiniLM). Set `MODEL_NAME=minilm_lr` to serve the lower-cost model.

## Data and disclosure

- **VideoMME sample** (`aintropy-ai/video-mme-sample10`, 270 questions). Task types are mapped to classes in `src/config.py`. `Object Reasoning` and `Spatial Reasoning` (49 rows) are excluded as ambiguous.
- **Custom queries** (`data/custom_train.csv`): the starter set was drafted with an LLM, then reviewed and extended with my own queries (rows with source `custom_added`).
- **Held-out set** (`data/test_heldout.csv`): drafted with an LLM and reviewed by me. It never appears in training, and `merge.py` and the tests check for question and group leakage.

## Known limitations

- Held-out is small (100) and written in a cleaner style than real traffic, so it scores higher than CV. Model differences are within noise.
- The classifier leans toward `frame`. Most held-out errors are short or abstract `whole_video` queries, event-style `clip` queries without time words, and indirect `multi_video` queries.
- VideoMME labels come from task types, not real user intent.

## Layout

```
src/        config, data build/merge, models, metrics, train, evaluate, serve, main
data/       committed CSVs
models/     trained models and thresholds
results/    CV/held-out tables, confusion matrices, coverage and calibration
tests/      pytest suite
docs/       summary and architecture diagram
run.yaml    commands used by the evaluator
```
