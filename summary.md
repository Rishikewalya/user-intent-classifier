# User Intent Classifier: summary (DRAFT, rewrite in your own words)

## 1. Problem and classes
A video-search router must decide which index to query. Each query type needs different retrieval:
- **whole_video**: "what is this about?" Uses video-level summaries. Frame-level search would miss the answer.
- **frame**: "what does the sign say?" One moment, so an image/OCR index.
- **clip**: "when does the dog jump?", counting, ordering. Needs temporal chunks.
- **multi_video**: "which recordings mention the launch?" Needs corpus-level search.

A **fallback** route handles low-confidence queries.

## 2. Data and labeling decisions
- VideoMME sample: 270 questions. I mapped task types to classes (Information Synopsis → whole_video; OCR, Attribute, Object Recognition, Spatial Perception → frame; Action, Temporal, Counting → clip).
- I **excluded Object Reasoning and Spatial Reasoning (49 rows)**: reading the questions showed they mix whole-video, frame and moment intents, so any single label would be noise.
- VideoMME has no multi-video queries and few natural whole-video ones, so I added custom queries (starter set LLM-drafted, then extended by me). Final training set: 395 rows (frame 137, clip 136, whole_video 78, multi_video 44).
- Almost every VideoMME question contains "in the video / according to the video", in all classes. That phrase carries no intent signal, so one variant strips it.
- Seeds and their paraphrases share a group ID and CV is grouped, so near-duplicates never straddle train and validation.

## 3. Features and models
Four models, same interface: (1) TF-IDF word+char n-grams + logistic regression; (2) + hand-crafted cues (temporal, count, summary, visual, multi-video words, length); (3) + boilerplate removal; (4) all-MiniLM-L6-v2 embeddings + logistic regression.
Finding: the hand-crafted cues did **not** help in CV (0.757 vs 0.783). I report that as measured.

## 4. Metrics
Accuracy and macro-F1 are standard but treat all errors equally. I added an **expected routing cost** from a cost matrix (`src/config.py`): routing too narrow loses the answer (e.g. multi_video → frame costs 5), routing too broad only wastes compute (frame → clip costs 1). I also report p50/p95 CPU latency, model size, and an **accuracy-vs-coverage** curve for the confidence threshold. Thresholds are chosen on cross-validation predictions, never on the held-out set.

## 5. Results
| Model | CV acc | Held-out acc | Held-out cost | p95 | Size |
|---|---|---|---|---|---|
| tfidf_lr | 0.783 | 0.86 | 0.52 | 0.99 ms | 0.7 MB |
| tfidf_clean_cues_lr | 0.760 | 0.89 | 0.45 | 1.12 ms | 0.7 MB |
| minilm_lr | 0.798 | 0.89 | 0.30 | 4.95 ms | about 90 MB |

Accuracy differences are within noise (std about 0.04 in CV, 100 held-out queries). MiniLM has the lowest routing cost but is about 5x slower and about 130x larger.
**Choice:** serve `tfidf_clean_cues_lr` (about 1 ms, 0.7 MB, no PyTorch); keep MiniLM as the option when misroutes are expensive.

**Fallback effect (held-out, threshold 0.75):** the classifier answers 70 queries itself at 98.6% accuracy (69/70); 30 go to the fallback, which contains 10 of the model's 11 errors.

## 6. Deployment
CPU-only FastAPI service (`/route`, `/health`), LRU cache on repeated queries, about 1 ms added before retrieval. Queries below the threshold go to a slower LLM classifier and are logged to `logs/lowconf.jsonl`; a human or stronger model labels them and they are added to training data for periodic retraining (the log stores the model's guess, not the true label). Scales horizontally: stateless, tiny model.

## 7. Limitations and next steps
- Held-out set is small and LLM-drafted, so it scores higher than CV; model differences are within noise.
- Errors cluster in short/abstract whole_video queries, event-style clip queries, and indirect multi_video queries; the model leans toward `frame`.
- VideoMME labels are a proxy for intent.
- Next: more real-style queries for weak classes, user-written test set, bootstrap intervals, an LLM fallback evaluation, ONNX export if latency ever matters.
