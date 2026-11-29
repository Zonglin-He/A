"""Evaluate the four frozen tree-direct training settings against native Qwen."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from source import ABLATION, HERE, LOCK, MODE, PLATFORMS, PROTOCOL, RUN, SETTINGS, TABLE
from source import batches, configure_features, digest, locked, read, write
from fit import choose
from predict_table import blind
from score_table import aggregates, compact, one, scorer_init, table


def predict():
    sys.addaudithook(blind)
    configure_features(False)
    from extent_core import ExtentRanker

    lock=locked()
    models,pins={},{}
    for setting in SETTINGS:
        d=RUN/"models"/setting
        info=read(d/"seal.json")
        checkpoint=d/"model.safetensors"
        assert info["checkpoint"]==digest(checkpoint) and info["selected"]["threshold"]=="argmax"
        assert info["steps"]==1536 and sum(info["presentations"].values())==147456
        if setting=="union":
            assert info["presentations"]==dict.fromkeys(PLATFORMS,49152)
        if setting=="waymo":
            assert info["frozen_lock"]==digest(LOCK) and info["checkpoint"]==lock["vehicle_checkpoint"]
        else:
            assert info["pins"]["freeze"]==digest(LOCK)
        model=ExtentRanker().cuda().eval()
        model.load_state_dict(load_file(checkpoint))
        models[setting]=model
        pins[setting]=digest(d/"seal.json")
    torch.set_float32_matmul_precision("high")
    output=RUN/"predictions"
    output.mkdir(exist_ok=True)
    for p in PLATFORMS:
        archived=ABLATION/"predictions"/f"{p}.json"
        original=TABLE/"predictions"/f"{p}.json"
        assert digest(archived)==read(archived.with_suffix(".seal.json"))["predictions"]
        assert digest(original)==read(original.with_suffix(".seal.json"))["payload"]
        previous,baseline=(iter(read(x)) for x in (archived,original))
        bank=ABLATION/"banks"/f"{p}-val"/"seal.json"
        assert digest(bank)==lock["val_banks"][p]
        output_rows=[]
        for meta,arrays in batches(f"{p}-val"):
            data=tuple(torch.as_tensor(arrays[f"{MODE}_{f}"],device="cuda") for f in ("nodes","edges","valid"))
            choices={name:choose(model,data,"argmax") for name,model in models.items()}
            for i,uid in enumerate(meta["uids"]):
                old,ref=next(previous),next(baseline)
                assert old["uid"]==ref["uid"]==uid
                pool=meta["rows"][MODE][i]["pool"]
                boxes={name:pool[j[i]] for name,j in choices.items()}
                assert boxes["waymo"]==old["boxes"]["tree_direct"],uid
                output_rows.append(dict(uid=uid,suffix=old["suffix"],native=ref["native"],ours=boxes))
        assert next(previous,None) is None and next(baseline,None) is None
        f=output/f"{p}.json"
        write(f,output_rows)
        write(f.with_suffix(".seal.json"),dict(n=len(output_rows),payload=digest(f),models=pins,
                       freeze=digest(LOCK),bank=digest(bank),labels_read=False,vehicle_exact=len(output_rows)))
        print("Tree-direct prediction seal",p,len(output_rows),flush=True)


def score():
    locked()
    conditions={}
    inv=read(TABLE/"inventory.json")
    models={k:read(RUN/"models"/k/"seal.json") for k in SETTINGS}
    pins={k:digest(RUN/"models"/k/"seal.json") for k in SETTINGS}
    for p in PLATFORMS:
        f=RUN/"predictions"/f"{p}.json"
        sealed=read(f.with_suffix(".seal.json"))
        assert sealed["payload"]==digest(f) and sealed["models"]==pins and not sealed["labels_read"]
        assert sealed["freeze"]==digest(LOCK) and sealed["vehicle_exact"]==sealed["n"]
        assert sealed["n"]==inv["platforms"][p]["val"]["official_queries"]
        conditions[p]=read(f)
    result={}
    old=read(TABLE/"scores-private.json")
    with ProcessPoolExecutor(12,initializer=scorer_init) as pool:
        for p,rows in conditions.items():
            label=TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(label)==inv["labels"][f"{p}-val"]
            truth={r["uid"]:r["box"] for r in read(label)}
            assert set(truth)=={r["uid"] for r in rows}
            result[p]=list(pool.map(one,((p,row,truth[row["uid"]]) for row in rows),chunksize=32))
            for (uid,got),(uid0,orig) in zip(result[p],old[p],strict=True):
                assert uid==uid0 and all(got[k]["frozen_qwen"]==orig[k]["frozen_qwen"] for k in got)
    perf={kind:aggregates(result,kind) for kind in ("official","oriented")}
    write(RUN/"results.json",dict(evaluation=perf,models=models,freeze=digest(LOCK),vehicle_prediction_matches=9694,
          all_target_predictions_sealed=True,table2_dataset=locked()["official_membership"]))
    lines=["# 极简版 Tree-Direct · 3EED Table 2", "",
           "四种正式训练配置共用冻结的层次绑定、统一构框、单层 Attention 和直接排序。每种配置使用同一预算和各自官方 Train 内部的录制校准。Vehicle-only 复用已封存权重，9,694 条 Val 预测逐框一致。Drone-only、Quadruped-only 和 Union 为按锁定配置训练的权重。Union 每步从三个平台各取 32 个视图。",
           "", "各格为 Acc@25 / Acc@50 / mIoU（%）。六方向宏平均覆盖三个单源模型的全部非对角迁移。",
           "", "## 官方指标", "",table(perf["official"]),"## 补充有向 IoU","",table(perf["oriented"]),
           "官方分母为 Vehicle 3,782、Drone 2,984、Quadruped 2,928，共 9,694。公开包的 Vehicle 仍缺少 6 段 Train 和 4 段 Val。所有 Qwen 回复及 Val 候选特征来自已核验的缓存。该评估使用项目已曝光的公开 Val。",
           "", "## 复现命令", "", "```bash",
           "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
           "study=studies/3eed_tree_direct_table2_20261129",
           "../.venv/bin/python -u $study/source.py freeze",
           "../.venv/bin/python -u $study/source.py build",
           "../.venv/bin/python -u $study/fit.py waymo drone quad union",
           "../.venv/bin/python -u $study/matrix.py predict",
           "../.venv/bin/python -u $study/matrix.py score", "```", "",
           "[冻结登记](METHOD_LOCK.json) · [配置](PROTOCOL.json) · [聚合结果](results.json) · [官方数据清单](../3eed_table2_extent_20261129/DATA_MEMBERSHIP.csv.gz)"]
    (RUN/"REPORT_ZH.md").write_text("\n".join(lines)+"\n")
    write(RUN/"release-seal.json",dict(outputs={p:digest(RUN/p) for p in ("results.json","REPORT_ZH.md")},
          scripts={p.name:digest(p) for p in HERE.glob("*.py")},lock=digest(LOCK),protocol=digest(PROTOCOL),
          models={p:digest(RUN/"models"/p/"model.safetensors") for p in SETTINGS}))
    print("Formal tree-direct report saved",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("predict","score"))
    predict() if p.parse_args().phase=="predict" else score()
