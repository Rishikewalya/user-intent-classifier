import json
import os
import time
import functools

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

from src.config import CLASSES, MODEL_DIR
from src.metrics import align

MODEL_NAME = os.environ.get("MODEL_NAME", "tfidf_clean_cues_lr")
model = joblib.load("%s/%s.joblib" % (MODEL_DIR, MODEL_NAME))
THRESHOLD = json.load(open(MODEL_DIR + "/thresholds.json"))[MODEL_NAME]
LOG_PATH = "logs/lowconf.jsonl"

os.makedirs("logs", exist_ok=True)
app = FastAPI(title="Video query intent router")


class Query(BaseModel):
    text: str


@functools.lru_cache(maxsize=20000)
def _classify(text):
    p = align(model.predict_proba([text]), model.classes_)[0]
    i = int(p.argmax())
    return CLASSES[i], float(p[i])


@app.post("/route")
def route(q: Query):
    label, conf = _classify(q.text.strip())
    decision = label if conf >= THRESHOLD else "fallback"
    if decision == "fallback":
        # production: send to an LLM classifier; log for the retraining loop
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps({"t": time.time(), "text": q.text,
                                "label": label, "conf": round(conf, 3)}) + "\n")
    return {"label": label, "confidence": round(conf, 3), "route": decision}


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "threshold": THRESHOLD}