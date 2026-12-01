"""P4 with unit-weight L2 on metric residuals and no center regularizer."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from norm_ablation import predict as predict_variant


def predict(frame, replies):
    return predict_variant(frame, replies, variant="plain_no_center")
