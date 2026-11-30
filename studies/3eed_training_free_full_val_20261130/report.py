"""Render full-Val paper results from aggregate data and verified receipts."""
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[2]/"runs/3eed-training-free-full-val-20261130"
METHOD=HERE.parents[1]/"QWEN_TRAINING_FREE_METHOD.json"
LABELS=dict(waymo="Vehicle",drone="Drone",quad="Quad")
COLUMNS=("acc25","acc50","miou")
ARMS=("historical_F","TF2")


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def row(*v):
    return "| "+" | ".join(map(str,v))+" |"


def table(headers,rows):
    return [row(*headers),row(*(["---"]*len(headers))),*rows,""]


def values(metrics):
    return " / ".join(f"{metrics[k]:.2f}" for k in COLUMNS)


def triple(less,more,bounds):
    return [f"{more[k]-less[k]:+.2f} [{bounds[k][0]:+.2f}, {bounds[k][1]:+.2f}]" for k in COLUMNS]


def summarize(r):
    off=r["result"]["official"]
    ori=r["result"]["oriented"]
    cache=r["cache"]
    n=sum(r["counts"].values())
    deltas=[]
    for p,name in LABELS.items():
        picked={a:off["platform"][a][p] for a in ARMS}
        deltas.append(row(name,*triple(*(picked[a] for a in ARMS),off["paired"]["platform"][p])))
    for k,name in (("pooled","查询加权"),("macro","平台等权")):
        deltas.append(row(name,*triple(*(off[k][a] for a in ARMS),off["paired"][k])))
    delta=off["pooled"]["TF2"]["miou"]-off["pooled"]["historical_F"]["miou"]
    bounds=off["paired"]["pooled"]["miou"]
    return "\n".join([
        "# 冻结 TF2 · 3EED 完整可用 Val",
        "",
        f"同一份注册 TF2 在全部 {n:,} 条可用官方单目标查询上单独推理。历史 F 使用已封存的 Union 模型预测，两套预测按平台、查询 UID 和相机后缀逐条核对。两组均用同一发布版评价器重评，Acc 阈值采用严格大于。无效预测以零分参与对应平台分母。",
        "",
        f"TF2 汇总 Acc@25 / Acc@50 / mIoU 为 **{values(off['pooled']['TF2'])}%**，历史 F 为 **{values(off['pooled']['historical_F'])}%**。查询加权 mIoU 差值为 **{delta:+.2f} pp**，录制级配对 95% CI 为 **[{bounds[0]:+.2f}, {bounds[1]:+.2f}] pp**。",
        "",
        "## 官方 3EED 指标",
        "",
        "各格为百分比。F 使用源域学习式核验器，TF2 在所有目标平台复用同一规则。匹配比较覆盖完整方法之间的差异。",
        "",
        *table(("平台","查询数","F Acc@25 / Acc@50 / mIoU","TF2 Acc@25 / Acc@50 / mIoU"),
               [row(name,f"{r['counts'][p]:,}",*(values(off["platform"][a][p]) for a in ARMS)) for p,name in LABELS.items()]+[
                   row("查询加权",f"{n:,}",*(values(off["pooled"][a]) for a in ARMS)),
                   row("平台等权","3 平台",*(values(off["macro"][a]) for a in ARMS))]),
        "## TF2 相对 F 的配对差值",
        "",
        "各格是 TF2 减 F 的百分点与录制级配对 95% 区间，重采样 10,000 次。",
        "",
        *table(("平台","Acc@25","Acc@50","mIoU"),deltas),
        "## 有向 3D IoU 补充",
        "",
        *table(("平台","F Acc@25 / Acc@50 / mIoU","TF2 Acc@25 / Acc@50 / mIoU"),
               [row(name,*(values(ori["platform"][a][p]) for a in ARMS)) for p,name in LABELS.items()]+[
                   row("查询加权",*(values(ori["pooled"][a]) for a in ARMS)),
                   row("平台等权",*(values(ori["macro"][a]) for a in ARMS))]),
        "## 缓存与覆盖",
        "",
        f"- 复用 {sum(cache['qwen_replies'].values()):,} 条查询的 2D/3D 原生读出。按 RGB 字节内容去重，复用 {cache['ground_reused']:,} 张的地面点与 Patch，补算 {cache['ground_added']:,} 张的同协议地面读出。新地面读出解析状态为 `{cache['ground_status']}`。",
        f"- 封存时有 {r['pilot_exact']:,} 条先前实验查询的 TF2 框及候选数逐条完全复放。历史 F 的官方和有向评分均与原封存分平台结果一致。",
        "- 公开 Vehicle Val 包缺四段官方清单内的录制。全部可用 Val 此前已参与项目开发。Vehicle、Drone、Quad 分别覆盖 "+ "、".join(str(r["recordings"][p]) for p in LABELS)+" 段录制。",
        "",
        *table(("平台","层次区域","深度恢复","Qwen 框回退","无框","尺寸投影改变最终框"),
               [row(LABELS[p],*(v["routes"].get(k,0) for k in ("hierarchy","depth_recovery","qwen_fallback")),
                    v["proposals"].get("0",0),v["projections"]) for p,v in r["census"].items()]),
        "[当前 TF2 登记](../../QWEN_TRAINING_FREE_METHOD.json) · [聚合数据](results.json) · [复现命令](README.md) · [冻结协议](PROTOCOL.json) · [封存哈希](release-seal.json)",
        ""
    ])


def main():
    result=read(RUN/"results.json")
    receipt=read(RUN/"release-seal.json")
    assert digest(RUN/"results.json")==receipt["result"]
    assert digest(RUN/"plan.json")==receipt["plan"] and read(RUN/"plan.json")["method"]==digest(METHOD)
    assert digest(RUN/"vision/seal.json")==receipt["vision"]
    assert sum(result["counts"].values())==9694 and result["pilot_exact"]==576
    for p,refs in receipt["predictions"].items():
        f=RUN/"predictions"/f"{p}.seal.json"
        seal=read(f)
        assert refs["tf2"]==digest(f) and not seal["labels_read"]
        assert seal["payload"]==digest(f.with_name(f"{p}.json"))
    (HERE/"REPORT_ZH.md").write_text(summarize(result),encoding="utf-8")
    for name in ("results.json","release-seal.json","prediction-lock.json"):
        copyfile(RUN/name,HERE/name)


if __name__=="__main__":
    main()
