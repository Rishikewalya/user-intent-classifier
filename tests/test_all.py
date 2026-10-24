import pandas as pd
from fastapi.testclient import TestClient
from sklearn.model_selection import StratifiedGroupKFold

from src.config import CLASSES, COST
from src.metrics import expected_cost
from src.models import CUES, clean_text, cue_matrix
from src.serve import app


def test_cues_fire():
    names = list(CUES)
    m = cue_matrix(["How many dogs are there?", "Describe the table"]).toarray()
    assert m[0][names.index("count")] == 1.0
    assert m[1][names.index("count")] == 0.0


def test_boilerplate_removed():
    assert "according to the video" not in clean_text("According to the video, how many?")


def test_cost_zero_for_perfect():
    assert expected_cost(["frame", "clip"], ["frame", "clip"]) == 0.0


def test_cost_hand_computed():
    assert expected_cost(["frame"], ["whole_video"]) == COST[1][0]


def test_cost_matrix_shape():
    assert len(COST) == len(CLASSES)
    assert all(len(row) == len(CLASSES) for row in COST)


def test_no_group_leakage():
    df = pd.read_csv("data/train.csv")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, va in cv.split(df.question, df.label, df.group.astype(str)):
        assert not set(df.group.iloc[tr].astype(str)) & set(df.group.iloc[va].astype(str))


def test_no_test_leak():
    tr = pd.read_csv("data/train.csv")
    te = pd.read_csv("data/test_heldout.csv")
    assert not set(tr.question) & set(te.question)
    assert not set(tr.group.astype(str)) & set(te.group.astype(str))


def test_labels_valid():
    for f in ["data/train.csv", "data/test_heldout.csv"]:
        assert pd.read_csv(f).label.isin(CLASSES).all()


def test_route_returns_valid_class():
    r = TestClient(app).post("/route", json={"text": "What color is the car?"})
    body = r.json()
    assert r.status_code == 200
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["label"] in CLASSES
    assert body["route"] in CLASSES + ["fallback"]