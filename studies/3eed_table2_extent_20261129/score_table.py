"""Score only after all four model receipts and all official Val predictions are sealed."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import platform as system
from time import perf_counter

import numpy as np
import torch

from common import PLATFORMS, RUN, SOURCES, UPSTREAM, digest, read, write
from metrics import init_evaluator, ious
from qwen_cache import NAMES, block_path, queue, LIMIT
from common import pieces
from train_models import PROTOCOL, protocol

METHODS = ("frozen_qwen", *SOURCES)
METRICS = ("acc25", "acc50", "miou")
NICE = dict(waymo="Vehicle",drone="Drone",quad="Quadruped",union="Union")
EVALUATOR = None


def scorer_init():
    global EVALUATOR
    torch.set_num_threads(1)
    EVALUATOR = init_evaluator()


def one(value):
    platform,row,truth = value
    outputs = {"frozen_qwen":row["native"],**row["ours"]}
    return row["uid"], ious(truth, outputs, platform, row["suffix"], EVALUATOR)


def summary(values):
    return dict(acc25=100*float((values>.25).mean()),
                acc50=100*float((values>.50).mean()), miou=100*float(values.mean()),
                n=int(len(values)))


def avg(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in METRICS}


def aggregates(results, kind):
    values = {p:{m:np.array([r[1][kind][m] for r in results[p]]) for m in METHODS} for p in PLATFORMS}
    per_platform = {m:{p:summary(values[p][m]) for p in PLATFORMS} for m in METHODS}
    by_union = {m:summary(np.concatenate([values[p][m] for p in PLATFORMS])) for m in METHODS}
    macro = {m:avg(list(per_platform[m].values())) for m in METHODS}
    transfers = {f"{s}_to_{t}":dict(frozen_qwen=per_platform["frozen_qwen"][t],
                                    ours=per_platform[s][t])
                 for s in PLATFORMS for t in PLATFORMS if s!=t}
    cross = {k:avg([v[k] for v in transfers.values()]) for k in ("frozen_qwen","ours")}
    return dict(platforms=per_platform, union_pooled=by_union, platform_macro=macro,
                transfers=transfers,cross_macro=cross)


def scheduler_summary():
    plan = read(RUN/"qwen/plan.json")
    engines = Counter()
    software, missing, completed = {},{},{}
    for name in NAMES:
        coverage = Counter()
        partial = 0
        for offset, block in pieces(queue(name,plan),LIMIT):
            p = block_path(name,offset)
            if not p.is_file():
                partial += len(block)
                continue
            loaded = read(p)
            assert loaded["plan"] == digest(RUN/"qwen/plan.json") and loaded["keys"] == [r["key"] for r in block]
            assert len(loaded["replies"])==len(block)
            engines[loaded["engine"]]+=len(block)
            coverage[loaded["engine"]]+=len(block)
            value = loaded["software"]
            assert software.setdefault(loaded["engine"], value) == value
        missing[name]=partial
        completed[name]=dict(coverage)
    assert not any(missing.values())
    receipt = dict(plan=plan, computed=dict(engines), computed_by_split=completed, software=software)
    pilots = ("fast-pilot.json", "shared-vision-pilot.json")
    receipt["backend_parity_pilots"] = {name:read(RUN/"qwen"/name) for name in pilots
                                         if (RUN/"qwen"/name).is_file()}
    return receipt


def compact(v):
    return " / ".join(f"{v[k]:.2f}" for k in METRICS)


def table(sheet, include_transfer_macro=True):
    columns = (*PLATFORMS,"union_pooled","platform_macro")
    text=["| Verifier 训练域 | 方法 | Vehicle Val | Drone Val | Quadruped Val | Union pooled | 平台等权宏平均 |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for k in METHODS:
        left = "—" if k=="frozen_qwen" else NICE[k]+"-only" if k!="union" else "Union"
        name = "Frozen Qwen" if k=="frozen_qwen" else "Ours"
        scores = {**sheet["platforms"][k],**{m:sheet[m][k] for m in columns[3:]}}
        line=" | ".join(compact(scores[p]) for p in columns)
        text.append(f"| {left} | {name} | {line} |")
    if not include_transfer_macro:
        return "\n".join(text)+"\n"
    text.append("")
    text.append("六个单源跨平台方向等权宏平均")
    text.append("")
    text.append("| Frozen Qwen | Ours |")
    text.append("| ---: | ---: |")
    text.append(f"| {compact(sheet['cross_macro']['frozen_qwen'])} | {compact(sheet['cross_macro']['ours'])} |")
    return "\n".join(text)+"\n"


def main():
    started=perf_counter()
    protocol()
    inventory = read(RUN/"inventory.json")
    model_seals = {s:read(RUN/"models"/s/"seal.json") for s in SOURCES}
    for p,lock in model_seals.items():
        assert lock["checkpoint"] == digest(RUN/"models"/p/"model.safetensors")
        assert lock["pins"]["protocol"] == digest(PROTOCOL)
    pins = {s:digest(RUN/"models"/s/"seal.json") for s in SOURCES}
    frames, receipts = {},{}
    for platform in PLATFORMS:
        base = RUN/"predictions"/f"{platform}.json"
        receipt = read(base.with_suffix(".seal.json"))
        assert receipt["payload"]==digest(base) and receipt["models"]==pins
        assert not receipt["labels_read"] and receipt["protocol"]==digest(PROTOCOL)
        assert receipt["n"]==inventory["platforms"][platform]["val"]["official_queries"]
        frames[platform]=read(base)
        receipts[platform]=receipt
    results, diagnostics = {},{}
    with ProcessPoolExecutor(10, initializer=scorer_init) as workers:
        for platform in PLATFORMS:
            split=f"{platform}-val"
            path=RUN/"labels-offline"/f"{split}.json"
            assert digest(path)==inventory["labels"][split]
            labels = {r["uid"]:r["box"] for r in read(path)}
            assert len(labels)==len(frames[platform]) and set(labels)=={r["uid"] for r in frames[platform]}
            jobs = ((platform,r,labels[r["uid"]]) for r in frames[platform])
            results[platform] = list(workers.map(one,jobs,chunksize=20))
            diagnostics[platform] = dict(
                invalid={k:sum((r["native"] if k=="frozen_qwen" else r["ours"][k]) is None
                               for r in frames[platform]) for k in METHODS},
                parse_counts={task:Counter(r["parses"].get(task,"missing_input") for r in frames[platform])
                              for task in ("2d","3d")},
                route=Counter(str(r["route"]) for r in frames[platform]),
                replaced={p:sum(r["replaced"][p] for r in frames[platform]) for p in SOURCES})
            print("Official scored",platform,len(results[platform]),flush=True)
    sheets={name:aggregates(results,name) for name in ("official","oriented")}
    (RUN/"MAIN_TABLE_ZH.md").write_text("# 3EED Table 2 单目标指代\n\n"
           "各格依次为 Acc@25 / Acc@50 / mIoU（%）。\n\n## 官方协议\n\n"
           +table(sheets["official"])+"\n## 补充有向 3D IoU\n\n"+table(sheets["oriented"]))
    write(RUN/"scores-private.json",results)
    write(RUN/"results.json",dict(evaluation=sheets,inventory=inventory,diagnostics=diagnostics,
          source_models=model_seals,qwen=scheduler_summary(),prediction_seals=receipts,
          oriented_protocol=dict(ground_truth_fields="first seven, as in _get_3eed_target_boxes",
              prediction_geometry="declared oriented geometry without AABB conversion",
              coordinate_frame="raw LiDAR", intersection="convex 3D intersection volume"),
          environment=dict(python=system.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name(),numpy=np.__version__,scipy=version("scipy"),
              transformers=version("transformers"),safetensors=version("safetensors")),
          scorer={str(p.relative_to(UPSTREAM)):digest(p) for p in (
              UPSTREAM/"src/joint_det_dataset.py",UPSTREAM/"src/grounding_evaluator.py",
              UPSTREAM/"utils/eval_det.py",UPSTREAM/"utils/box_util.py")},
          label_access_after_all_prediction_seals=True, seconds=perf_counter()-started))


if __name__=="__main__":
    main()
