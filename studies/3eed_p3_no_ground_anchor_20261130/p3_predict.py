"""P3 inference with identical P2 binding and no LiDAR soft face terms."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p2_simplified_20261130"))

from p2_predict import bind, prepare, solve

NOMINAL = (1.0,)


def solve_p3(scene, world, ids):
    return solve(scene, world, ids, None, NOMINAL)


def predict(frame, replies):
    scene, world = prepare(frame, replies)
    ids = np.empty(0, dtype=int) if world is None else bind(scene, world)[0]
    boxes, _ = solve_p3(scene, world, ids)
    return {"box": boxes["1.0"]}
