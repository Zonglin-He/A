"""Time resident batch-one inference on the same queries as the Lean paper measurements."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import sys
from time import perf_counter

import numpy as np
import torch

from native import PLATFORMS, RUN, TABLE, blind, configure, forward, load_model, read, write


def latency():
    configure()
    net, sizes, proof = load_model("released_union")
    sys.addaudithook(blind)
    result = {}
    with torch.inference_mode(), ThreadPoolExecutor(1) as worker:
        for platform in PLATFORMS:
            rows = read(TABLE / "inputs" / f"{platform}-val.json")
            rows = sorted(rows, key=lambda row: sha256(("lean-efficiency|" + row["uid"]).encode()).digest())[:13]
            forward(net, rows[:1], worker)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for row in rows[1:]:
                begin = perf_counter()
                forward(net, [row], worker)
                torch.cuda.synchronize()
                times.append(perf_counter() - begin)
            result[platform] = dict(n=len(times), mean_ms=1000 * float(np.mean(times)),
                                    median_ms=1000 * float(np.median(times)), p90_ms=1000 * float(np.quantile(times, .9)),
                                    peak_allocated=torch.cuda.max_memory_allocated())
    write(RUN / "latency.json", dict(platforms=result, params=sizes, checkpoint=proof["checkpoint"],
                                   torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                                   scope="Resident batch 1, 12 per platform, includes input load, tokenization, network and readout"))


if __name__ == "__main__":
    latency()
