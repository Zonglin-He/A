"""Sealed inputs for the 3EED Table 2 matched evaluation."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = REPO.parent
RUN = WORK / "runs/3eed-table2-extent-20261129"
DATA = WORK / "assets/data/3eed_dataset"
UPSTREAM = WORK / "assets/upstream-3eed"
PLATFORMS = ("waymo", "drone", "quad")
VIEWS = ("F", "FL", "FR", "SL", "SR")
SOURCES = (*PLATFORMS, "union")
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
MODEL = WORK / "assets/models/Qwen3-VL-4B-Instruct" / REVISION
sys.path.insert(0, str(REPO / "tools/3eed_recovery"))
from run_qwen_3eed import digest, read, source_paths


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def key(*items):
    return sha256(json.dumps(items, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=None)
def image_hash(path):
    return digest(Path(path))


def configure():
    source_paths(UPSTREAM)


def pieces(rows, block):
    for i in range(0, len(rows), block):
        yield i, rows[i:i+block]
