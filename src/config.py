CLASSES = ["whole_video", "frame", "clip", "multi_video"]

TASK_TO_CLASS = {
    "Information Synopsis": "whole_video",
    "OCR Problems": "frame",
    "Attribute Perception": "frame",
    "Object Recognition": "frame",
    "Spatial Perception": "frame",
    "Action Recognition": "clip",
    "Action Reasoning": "clip",
    "Temporal Perception": "clip",
    "Temporal Reasoning": "clip",
    "Counting Problem": "clip",
}

# Task types whose questions don't reliably indicate a retrieval scope.
# Excluded from training by default; reported as a limitation.
AMBIGUOUS = ["Object Reasoning", "Spatial Reasoning"]

# COST[true][pred], rows/cols in CLASSES order.
# Routing too NARROW can miss the answer (high cost);
# routing too BROAD only wastes compute (low cost).
COST = [
    #  wv  frame clip multi
    [0,   4,    3,   1],   # true whole_video: a narrow index misses the global answer
    [2,   0,    1,   2],   # true frame: broader routes still contain the frame, just costlier
    [2,   3,    0,   2],   # true clip: a single frame can't capture a time span
    [4,   5,    4,   0],   # true multi_video: single-video routes can't answer it at all
]

DATA_DIR = "data"
MODEL_DIR = "models"
RESULTS_DIR = "results"