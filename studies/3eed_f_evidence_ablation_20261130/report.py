"""Export the evidence ablation and a prespecified ROI-density analysis."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[2]/"runs/3eed-f-evidence-ablation-20261130"
PLATFORMS={"waymo":"Vehicle","drone":"Drone","quad":"Quadruped"}
GRID=("full","px1","px2","A","px8")
SPLIT=("A","B","C","D")
NAME=dict(full="Full Points",px1="1×1",px2="2×2",A="4×4 · A",px8="8×8",
          B="B · 两份独立",C="C · 完整共享",D="D · 共享＋留出审计")
METRICS=("acc25","acc50","miou")
BINS=("0–10","11–30","31–100",">100","无有效二维或三维读出")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(columns, rows):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in (columns,["---"]*len(columns),*rows))


def fmt(metrics):
    return " / ".join(f"{metrics[k]:.2f}" for k in METRICS)


def density(proof, metrics):
    cells=defaultdict(lambda:defaultdict(list))
    for p in PLATFORMS:
        prediction=RUN/"predictions"/f"{p}.json"
        stamp=prediction.with_suffix(".seal.json")
        assert sha(stamp)==proof["predictions"][p] and sha(prediction)==read(stamp)["payload"]
        deltas=defaultdict(list)
        for pred,evals in zip(read(prediction),read(prediction.with_suffix(".scores.json")),strict=True):
            assert pred["uid"]==evals["uid"]
            c=pred["cases"]["A"]["evidence"]
            if c:
                n=c["window"]
                band=next(name for limit,name in zip((10,30,100,float("inf")),BINS) if n<=limit)
            else:
                band=BINS[-1]
            for a,(final,_) in evals["scores"]["official"].items():
                cells[band][a].append(final)
                deltas[a].append(final)
        for a,v in deltas.items():
            assert abs(np.mean(v)*100-metrics[a]["prediction"]["platform"][p]["miou"])<1.e-10
    return {b:{a:dict(n=len(v),miou=float(np.mean(v)*100),acc50=float((np.asarray(v)>.5).mean()*100))
               for a,v in cells[b].items()} for b in BINS}


def build():
    receipt=read(RUN/"release-seal.json")
    assert sha(RUN/"results.json")==receipt["results"] and sha(RUN/"lock.json")==receipt["lock"]
    result=read(RUN/"results.json")
    runtime=read(RUN/"timing.json")
    assert runtime["lock"]==receipt["lock"]
    audit_switch=read(RUN/"audit-invariance.json")
    assert audit_switch["lock"]==receipt["lock"] and audit_switch["exact_boxes_routes_features"]
    assert audit_switch["code"]==sha(HERE/"verify_audit.py")
    cost=runtime["geometry_and_features"]
    official=result["metrics"]["official"]
    census=result["census"]
    distribution=density(receipt,official)
    subset=("full","C","D")

    def aggregate(group):
        return table(["实验","Acc@25","Acc@50","mIoU","Oracle mIoU","mIoU 差值及配对 95% CI","每平台中位 ms · V / D / Q"],
          [(NAME[a],*(f"{v:.2f}%" for v in [m["acc25"],m["acc50"],m["miou"],o["miou"]]),
            "—" if a=="A" else (f"{m['miou']-official['A']['prediction']['pooled']['miou']:+.2f} pp "
                f"[{result['paired95_pp'][a]['miou'][0]:+.2f}, {result['paired95_pp'][a]['miou'][1]:+.2f}]"),
            " / ".join(f"{cost[p][a]['median_ms']:.2f}" for p in PLATFORMS))
            for a in group for m,o in [(official[a]["prediction"]["pooled"],official[a]["oracle"]["pooled"])]])

    content=["# F · 像素格回波筛选与证据划分",
    "在全部 9,694 条公开可用 3EED Val 查询上，按查询配对评估原 F 与 7 个证据变体。新变体分别使用匹配的 Union 核验器，原 F 使用其封存权重。冻结的两次 Qwen 读出、两个朝向、构框规则与最多 18 个候选的预算一致。",
    "- **Full Points 有小幅收益。** 原 4×4 已保留 Vehicle、Drone、Quad 有效投影回波的 95.48%、98.98%、99.66%。Full 对原 F 的 Acc@50 提升 0.65 pp，Oracle mIoU 只提高 0.01 pp。Full、1×1 与 2×2 的实测 mIoU 相差不到 0.02 pp。\n- **共享证据的增益更大。** C 比原 F 的 mIoU 高 0.50 pp、Acc@50 高 1.05 pp。Quad 的 mIoU 提高 0.99 pp；Drone 的 Acc@50 下降 0.23 pp。C 的几何与特征耗时也更高。D 仍有独立 Audit，mIoU 增益为 0.35 pp。\n- B 将 Audit 份额拨给 Selection，mIoU 略降。C 和 D 同时改变拟合点量与角色重叠程度，结果支持当前共享策略的效用，尚不足以单独归因自我确认偏差。本轮两组消融各固定一个因素，Full 回波与完整共享的组合尚无结果。",
    "## 1. 回波筛选",
    "改变图像内真实 LiDAR 回波的最近深度筛选。Full 保留所有有效投影回波。一个像素格可包含不同物理射线的回波。各组证据角色均用原 4px 格哈希，并共用原 Fit 场景采样、地面估计与 PCA 算法。候选区域改变会间接影响 PCA 结果。",
    aggregate(GRID),
    "## 2. Fit / Selection / Audit",
    "本组固定 4×4。A 是冻结 F。B 把原 Audit 份额给 Selection，保留原 Fit。C 把全部保留回波交给两种角色。D 将原 Fit＋Selection 用于两种角色，原 Audit 独立。Fit 场景仍使用原 16,384 次抽样与去重，仅按角色切换排除规则。Audit 统计在正式 F 推理中已经关闭。",
    aggregate(SPLIT),
    "## 三个平台及候选池",
    "每格依次是官方 Acc@25 / Acc@50 / mIoU（%）。最后一列为三个平台各自的 Oracle mIoU，Oracle 使用 GT 做离线诊断。",
    table(["实验",*PLATFORMS.values(),"Oracle mIoU · V / D / Q"],[(NAME[a],*(fmt(official[a]["prediction"]["platform"][p]) for p in PLATFORMS),
            " / ".join(f"{official[a]['oracle']['platform'][p]['miou']:.2f}" for p in PLATFORMS)) for a in NAME]),
    "## 实际分配与审计",
    "计数基于有有效读出并有可见二维窗口的查询。重复帧的不同查询分别计算。窗口内 Fit/Selection 是每查询的候选观测池，实际每个区域的见证射线仍由原关联规则确定。",
    table(["实验","目标平台","有效窗计数","有效投影回波保留率","窗内 Fit / Selection / Audit 份额","Fit–Selection 共用份额","物理构框率","候选均数"],
          [(NAME[a],title,c["observed"],f"{100*e['retained']/max(e['projected'],1):.2f}%",
            " / ".join(f"{100*e[k]/max(e['window'],1):.1f}%" for k in ("fit","selection","audit")),
            f"{100*e['shared']/max(e['window'],1):.1f}%",
            f"{100*sum(c['routes'].get(k,0) for k in ('physical','depth_recovery'))/sum(c['routes'].values()):.2f}%",f"{c['candidate_mean']:.2f}")
           for a in NAME for p,title in PLATFORMS.items() for c in [census[p][a]] for e in [c["evidence"]]]),
    table(["独立审计","平台","Audit 射线实例","首交变化实例","首交保持率"],
          [(NAME[a],title,f"{c.get('audit_rays',0):,}",f"{c.get('audit_changes',0):,}",
            f"{100*(1-c['audit_changes']/c['audit_rays']):.3f}%" if c.get("audit_rays") else "—")
           for a in ("A","D") for p,title in PLATFORMS.items() for c in [census[p][a]["geometry"]]]),
    "Audit 未启用的配置没有独立审计统计。各组保留用于构框的 Selection 首交检查。报告中的 Audit 保持率以射线实例计。另对每平台 32 条查询，分别用 A 和 D 共做 192 次 Audit 开关配对回放，框、读出路径和核验器输入数组逐项完全一致。 [回放凭据](audit-invariance.json)",
    "## 按原 4×4 窗口回波数分层",
    "采用共同的 A 回波计数分组，避免按各组处理结果改变样本组成。分组差值为描述性统计。",
    table(["窗口回波数","查询数","A mIoU","Full − A","共享 C − A","共享 D − A"],
          [(b,group["A"]["n"],f"{group['A']['miou']:.2f}%",*(f"{group[a]['miou']-group['A']['miou']:+.2f} pp" for a in subset))
           for b,group in distribution.items() if group]),
    "## 计时与范围",
    "每平台固定哈希抽取 48 条，用同一单进程依次运行各组。按查询交错配置顺序，先预热文件页缓存。耗时含候选几何及特征编码。冻结 Qwen 的两次前向和相同大小的核验器推理没有计入这一列。完整的中位数、均值和 P90 均随结果发布。",
    "按录制分层做 10,000 次配对 bootstrap。公开 Val 已有项目研发表现曝光，四段 Vehicle Val 录制未随公开包提供。缺失预测以零分计入。",
    "[完整官方及有向指标](results.json) · [计时](timing.json) · [密度分层](density.json) · [冻结协议](PROTOCOL.json) · [复现命令](README.md)"]
    (HERE/"REPORT_ZH.md").write_text("\n\n".join(content)+"\n",encoding="utf-8")
    (HERE/"density.json").write_text(json.dumps(distribution,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for name in ("results.json","timing.json","audit-invariance.json","release-seal.json","lock.json"):
        shutil.copyfile(RUN/name,HERE/name)
    sources={a:read(RUN/"models"/a/"seal.json") for a in result["models"]}
    (HERE/"receipts.json").write_text(json.dumps(sources,separators=(",",":"))+"\n",encoding="utf-8")


if __name__=="__main__":
    build()
