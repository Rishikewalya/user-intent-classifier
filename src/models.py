import re
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

# ---------- text cleaning ----------
# VideoMME questions almost all contain these phrases, in every class,
# so they carry no intent signal and let the model learn dataset style.
BOILERPLATE = re.compile(
    r"\b(based on the video|according to the video|as depicted in the video|"
    r"as shown in the video|in the video|in this video|of the video|the video)\b",
    flags=re.IGNORECASE,
)

def clean_text(t):
    t = BOILERPLATE.sub(" ", str(t))
    return re.sub(r"\s+", " ", t).strip().lower()

def raw_text(t):
    return str(t).lower()

# ---------- hand-crafted cue features ----------
CUES = {
    "temporal":  r"\b(before|after|then|while|during|between|first|last|finally|"
                 r"start|beginning|end|when|moment|minute|second|order|sequence)\b",
    "count":     r"\b(how many|number of|count|how often|how long)\b",
    "summary":   r"\b(overall|summar\w*|gist|overview|synopsis|theme|entire|whole|"
                 r"throughout|main|general\w*|recap|takeaways?)\b",
    "visual":    r"\b(colou?r|wearing|written|say|says|sign|text|logo|shape|holding|"
                 r"brand|number|label|caption|displayed|shown|screen)\b",
    "multi":     r"\b(compare|across|which videos|videos|recordings|all|every|any of|"
                 r"archive|library|collection|corpus|episodes|feeds|between the two|"
                 r"differ\w*|similar)\b",
    "timestamp": r"\b\d{1,2}:\d{2}\b|\bminute \d+\b|\bsecond \d+\b",
}

def cue_matrix(texts):
    rows = []
    for t in texts:
        t = str(t).lower()
        row = [1.0 if re.search(p, t) else 0.0 for p in CUES.values()]
        row.append(min(len(t.split()) / 30.0, 2.0))   # length feature
        rows.append(row)
    return csr_matrix(np.array(rows))

class CueTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return cue_matrix(X)

# ---------- TF-IDF + logistic regression ----------
def make_tfidf(use_cues, clean):
    pre = clean_text if clean else raw_text
    feats = [
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, preprocessor=pre)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 sublinear_tf=True, preprocessor=pre)),
    ]
    if use_cues:
        feats.append(("cues", CueTransformer()))
    return Pipeline([
        ("f", FeatureUnion(feats)),
        ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", C=5)),
    ])

# ---------- sentence embeddings + logistic regression ----------
class MiniLMLR(object):
    def __init__(self, name="sentence-transformers/all-MiniLM-L6-v2", clean=True):
        self.name = name
        self.clean = clean
        self.lr = LogisticRegression(max_iter=3000, class_weight="balanced", C=5)
        self._enc = None

    def _encode(self, texts):
        if self._enc is None:
            from sentence_transformers import SentenceTransformer
            self._enc = SentenceTransformer(self.name, device="cpu")
        prep = clean_text if self.clean else str
        return self._enc.encode([prep(t) for t in texts], batch_size=64,
                                normalize_embeddings=True, show_progress_bar=False)

    def fit(self, texts, y):
        self.lr.fit(self._encode(texts), y)
        return self

    def predict_proba(self, texts):
        return self.lr.predict_proba(self._encode(texts))

    @property
    def classes_(self):
        return self.lr.classes_

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_enc"] = None          # don't pickle the encoder; reload on demand
        return d

# ---------- registry used by train/evaluate/serve ----------
MODELS = {
    "tfidf_lr":            lambda: make_tfidf(use_cues=False, clean=False),
    "tfidf_cues_lr":       lambda: make_tfidf(use_cues=True,  clean=False),
    "tfidf_clean_cues_lr": lambda: make_tfidf(use_cues=True,  clean=True),
    "minilm_lr":           lambda: MiniLMLR(),
}