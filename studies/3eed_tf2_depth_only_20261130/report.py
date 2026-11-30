"""Build the report from the sealed direct-depth full-Val scores."""
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[2]/"runs/3eed-tf2-depth-only-20261130"
NAMES=dict(waymo="Vehicle",drone="Drone",quad="Quad")
LABELS=dict(TF2="冻结 TF2",D1="D1 · 深度窗＋原地面",D2="D2 · 深度窗＋仅局部地面")
METRICS=("acc25","acc50","miou")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def row(*items):
    return "| "+" | ".join(map(str,items))+" |"


def table(headers,rows):
    return [row(*headers),row(*(["---"]*len(headers))),*rows,""]


def scores(values):
    return " / ".join(f"{values[m]:.2f}" for m in METRICS)


def ci(x):
    return f"[{x[0]:+.2f}, {x[1]:+.2f}]"


def report(results):
    official=results["metrics"]["official"]
    oriented=results["metrics"]["oriented"]
    platform=official["platform"]
    pooled=official["pooled"]
    details=results["audit"]
    n=sum(results["n"].values())
    falls=sum(sum(r.values()) for r in results["exact_fallback_replay"].values())
    g1=sum(p["D1"]["global_fit_queries"] for p in details.values())
    g2=sum(p["D2"]["global_fit_queries"] for p in details.values())
    local=sum(p["D2"]["local_sites"] for p in details.values())
    checked=sum(p["D2"]["checked_sites"] for p in details.values())
    summary=[]
    for a,b in (("D1","TF2"),("D2","D1"),("D2","TF2")):
        key=f"{a}-{b}"
        groups=official["paired"][key]
        for p,label in (*NAMES.items(),("pooled","查询加权")):
            measures={k:pooled[k] if p=="pooled" else platform[k][p] for k in (a,b)}
            limits=groups["pooled"] if p=="pooled" else groups["platform"][p]
            summary.append(row(f"{a} − {b}",label,
                               *(f"{measures[a][m]-measures[b][m]:+.2f} {ci(limits[m])}" for m in METRICS)))
    audit=[]
    for p,entries in details.items():
        for a,r in entries.items():
            coverage=100*r["local_sites"]/r["checked_sites"] if r["checked_sites"] else 0.
            counts=r["routes"]
            audit.append(row(NAMES[p],a,counts.get("depth_only",0),counts.get("qwen_fallback",0),
                             counts.get("missing_3d",0),r["global_fit_queries"],f"{coverage:.2f}%",
                             r["local_anchor_queries"],r["changed_vs_tf2"]))
    return "\n".join([
        "# TF2 几何前端简化 · 深度窗口与局部地面",
        "",
        f"在相同的 {n:,} 条可用 3EED Val 上配对冻结 TF2。所有版本复用 Qwen 回复、原生 Patch 网格与地面种子，新增模型调用和训练步数均为零。",
        "",
        f"- D1 以唯一的最大前景深度窗替代三维区域树与区域评分，查询加权 mIoU 变化 **{pooled['D1']['miou']-pooled['TF2']['miou']:+.2f} pp**，95% CI 为 **{ci(official['paired']['D1-TF2']['pooled']['miou'])} pp**。",
        f"- D2 在 D1 上删除全局地面拟合，查询加权 mIoU 变化 **{pooled['D2']['miou']-pooled['D1']['miou']:+.2f} pp**，95% CI 为 **{ci(official['paired']['D2-D1']['pooled']['miou'])} pp**。",
        f"- D1 执行全局地面拟合的查询有 {g1:,} 条，D2 为 {g2:,} 条。D2 实测窗内局部地面命中率为 {100*local/checked:.2f}%，无法判定地面的回波保留在深度窗候选中。",
        "",
        "## 固定实现",
        "",
        "D1 沿用 TF2 现有深度窗函数。窗口宽度为 Qwen 参考框在光轴上的跨度乘 0.8，至少五个前景点才生成物理框。D2 仅用种子对应的真实 LiDAR 点估计局部高度。五个最近点位于 3 m 内且高度 MAD 不超过 0.20 m 时采用中位高度。缺少局部估计的参考框底面采用可见点下界。",
        "",
        f"两组复用 Qwen/PCA 双朝向、解析尺寸投影、首交复核和相同射线残差。TF2 中所有 {falls:,} 条层次路径以外的查询，D1 逐框重放了原输出、选择索引和尺寸投影状态。D2 不需要场景取样，也不调用全局平面估计。局部点查询仍由 KD-tree 实现。",
        "",
        "## 官方 3EED 分平台结果",
        "",
        "每格依次为 Acc@25 / Acc@50 / mIoU（%），缺失框按零分计入。",
        "",
        *table(("平台","查询数",*LABELS.values()),
               [row(label,f"{results['n'][p]:,}",*(scores(platform[a][p]) for a in LABELS)) for p,label in NAMES.items()]+[
                   row("查询加权",f"{n:,}",*(scores(pooled[a]) for a in LABELS)),
                   row("平台等权","3 平台",*(scores(official["macro"][a]) for a in LABELS))]),
        "## 录制级配对统计",
        "",
        "单位为百分点，各格依次写差值与 95% 区间。重采样以录制为单位。",
        "",
        *table(("对照","平台","Acc@25","Acc@50","mIoU"),summary),
        "## 构框与地面证据审计",
        "",
        *table(("平台","版本","深度窗","Qwen 回退","缺 3D","全局拟合查询","窗内局部地面覆盖","局部锚定查询","框与 TF2 不同"),audit),
        "三平台录制数为 Vehicle 93、Drone 2、Quad 3。这些 Val 录制已有研发曝光，Vehicle 公开包缺少四段正式清单中的录制。三个版本在所有可用查询上配对。所有新预测均在读取标注评分前封存。正式推理入口仍为 TF2。",
        "",
        "## 有向 3D IoU 补充",
        "",
        *table(("平台",*LABELS.values()),
               [row(label,*(scores(oriented["platform"][a][p]) for a in LABELS)) for p,label in NAMES.items()]+[
                   row("查询加权",*(scores(oriented["pooled"][a]) for a in LABELS))]),
        "[代码与复现](README.md) · [冻结协议](PROTOCOL.json) · [聚合数据](results.json) · [预测哈希](release-seal.json)",
        ""
    ])


def main():
    f=RUN/"results.json"
    result=load(f)
    proof=load(RUN/"release-seal.json")
    assert proof["result"]==digest(f) and proof["lock"]==digest(RUN/"lock.json")
    assert sum(result["n"].values())==9694
    for p,sha in proof["predictions"].items():
        path=RUN/"predictions"/f"{p}.seal.json"
        sealed=load(path)
        assert sha==digest(path) and not sealed["labels_read"]
        assert sealed["payload"]==digest(path.with_name(f"{p}.json"))
    (HERE/"REPORT_ZH.md").write_text(report(result),encoding="utf-8")
    for name in ("results.json","lock.json","release-seal.json"):
        copyfile(RUN/name,HERE/name)


if __name__=="__main__":
    main()
