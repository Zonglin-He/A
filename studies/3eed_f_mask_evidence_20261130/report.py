"""Release aggregate statistics for the archived development panel."""
import json
from pathlib import Path
from shutil import copyfile

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "runs/3eed-f-mask-evidence-20261130"
ORDER = ("waymo","drone","quad")
NAMES = dict(waymo="Vehicle",drone="Drone",quad="Quad")
VARIANTS = {
    "G0-union":("G0 · F6", "G0-oracle"),
    "G2":("G2 · 目标 Mask", "G2-oracle"),
    "G3":("G3 · 地面 Mask", "G3-oracle"),
    "G4":("G4 · 两种 Mask 与 Patch", "G4-oracle"),
    "G5-union":("G5 · G4 候选＋匹配排序器", "G4-oracle"),
}


def load(name):
    return json.loads((OUT/name).read_text())


def metric(row):
    return " / ".join(f"{row[k]:.2f}" for k in ("acc25","acc50","miou"))


def row(*cells):
    return "| " + " | ".join(map(str,cells)) + " |"


def table(titles, lines):
    return [row(*titles),row(*(["---"]*len(titles))),*lines,""]


def ci(limits):
    lo,hi = limits
    return f"[{lo:+.2f}, {hi:+.2f}]"


def oracle(d):
    s = d["metrics"]["official"]
    lines = [
        "# G · 指代 Mask 与三维物理支持",
        "",
        "沿用 F-Patch 的 576 条 3EED Val 查询，每平台 192 条。Vehicle、Drone 和 Quad 的 Val 分别包含 93、2 和 3 段录制。Val 已用于研发。",
        "",
        "## G1 · 理想物理支持诊断",
        "",
        "用标注三维框筛选投影到有效图像范围的实测 LiDAR 点，仅将成员集合送入构框。构框仍用 F6 的地面、Qwen/PCA 朝向与共享观测区间。选中点不足五个或构框失败时沿用 G0。标注框内点是实例归属代理，Oracle 只用于离线归因。",
        "",
        "各格为官方 Acc@25 / Acc@50 / mIoU，单位 %。",
        "",
        *table(("方法或候选池","576 条查询"),
               [row(label,metric(s[k]["pooled"])) for k,label in (
                   ("g0_selected","G0 · F6 预测"),("g1_selected","G1 · 原 F6 排序器"),
                   ("g0","G0 候选 Oracle"),("g1","G1 候选 Oracle"),("combined","G0 与 G1 候选并集 Oracle"))]),
    ]
    delta = s["g1"]["pooled"]["miou"]-s["g0"]["pooled"]["miou"]
    limits = ci(d["paired_g1_minus_g0_ci95"]["official"]["miou"])
    lines.extend([f"G1 候选 Oracle 的配对 mIoU 增量为 {delta:+.2f} pp，按录制重采样的 95% CI 为 {limits} pp。下表只包含 G1 成功构框的记录，中心误差为该候选池最低中心误差的中位数。", ""])
    lines.extend(table(("平台","适用数","G0 Oracle mIoU","G1 Oracle mIoU","中心误差中位数，m"),
               [row(NAMES[p],f"{v['used']}/{v['n']}",f"{v['conditional_oracle']['g0']:.2f}%",
                    f"{v['conditional_oracle']['g1']:.2f}%",f"{v['center_median']['g0']:.3f} → {v['center_median']['g1']:.3f}")
                for p,v in d["platforms"].items()]))
    average = d["average_candidates"]
    oriented = d["metrics"]["oriented"]
    lines.extend([
        f"G1 将单个目标支持送入构框，平均候选数从 {average['g0']:.2f} 降至 {average['g1']:.2f}。候选并集衡量 G0 还提供了多少互补候选。有向 Oracle mIoU 从 {oriented['g0']['pooled']['miou']:.2f}% 升至 {oriented['g1']['pooled']['miou']:.2f}%。",
        "",
    ])
    return lines


def conditional_mask_effects():
    buckets = {a:[] for a in ("G2","G3","G4")}
    joint = []
    target_masks = {p:0 for p in ORDER}
    for p in ORDER:
        scored = load(f"predictions/{p}.scores.json")
        predicted = load(f"predictions/{p}.json")
        for s,r in zip(scored,predicted,strict=True):
            assert s["uid"] == r["uid"]
            target_masks[p] += int(r["candidates"]["G2"]["target_mask"])
            y = s["official"]
            for a,values in buckets.items():
                if r["candidates"][a]["applied"]:
                    values.append((y[a]-y["G0-union"], y[a+"-oracle"]-y["G0-oracle"]))
            if all(r["candidates"][a]["applied"] for a in ("G3","G4")):
                joint.append((y["G4"]-y["G3"], y["G4-oracle"]-y["G3-oracle"]))
    measures = []
    for a,values in (*buckets.items(),("G4 对照 G3，均生效",joint)):
        gap = [100*sum(v)/len(values) for v in zip(*values,strict=True)] if values else None
        measures.append(row(a,len(values),*(f"{d:+.2f}" for d in gap)) if gap else row(a,0,"—","—"))
    coverage = "、".join(f"{NAMES[p]} {n}/192" for p,n in target_masks.items())
    return [f"Val 上可解码的目标 Mask 数为 {coverage}。各行只统计新构造生效的查询，并与同批查询的对照配对。前三行以 G0 为对照，差值单位为 pp。",
            "",
            *table(("变体","适用查询","预测 mIoU 变化","候选 Oracle mIoU 变化"),measures)]


def real_masks(s):
    official = s["metrics"]["official"]
    oriented = s["metrics"]["oriented"]
    pooled = lambda a:official[a]["pooled"]
    lines = ["## G2–G5 · 冻结指代分割",
             "",
             "目标 Mask 使用原图和原始语言表达，取首个像素解码结果。地面使用固定文本提示，每张图一次，合并该请求返回的像素 Mask。两种 Mask 都以 0.5 的 alpha 阈值回投真实 LiDAR。G2–G4 固定 F6 的 Union 核验器，G5 在同一 G4 候选池上按源域重新拟合核验器。",
             "",
             *table(("变体","官方 Acc@25 / Acc@50 / mIoU","官方 Oracle mIoU","有向 mIoU"),
                    [row(label,metric(pooled(a)),f'{pooled(pool)["miou"]:.2f}%',
                         f'{oriented[a]["pooled"]["miou"]:.2f}%') for a,(label,pool) in VARIANTS.items()]),
             *table(("变体","Vehicle","Drone","Quad"),
                    [row(label,*(metric(official[a]["platform"][p]) for p in ORDER)) for a,(label,_) in VARIANTS.items()]),
             *table(("配对对照","95% CI · Acc@25","95% CI · Acc@50","95% CI · mIoU"),
                    [row(label.replace(" minus "," − "),*(ci(v[k]) for k in ("acc25","acc50","miou"))) for label,v in s["paired"].items()]),
             "### 物理证据可用性",
             "",
             *table(("平台","变体","新构造生效","Mask 地面拟合","区内回波归属代理","平均候选数"),
                    [row(NAMES[p],a,f'{m["applied"]}/192',f'{m["ground_used"]}/192',
                         f'{100*m["membership_proxy"]:.2f}%',f'{m["average_candidates"]:.2f}')
                     for p in ORDER for a,m in s["audit"][p].items()]),
             "回波归属代理要求至少一个物理区域内半数以上的点位于标注框内。G2 和 G4 仅在目标 Mask 构框成功时采用新候选。G3 在 Mask 地面拟合可用时采用其结果。无有效 Qwen 二维框的查询沿用 G0。Mask 地面采用率衡量拟合可用性。",
             "",*conditional_mask_effects()]
    typed = s["strict_cross"]["official"]
    lines += ["## 单源跨平台迁移",
              "",
              "G0 和 G5 每个方向都使用同一源平台的 Train 拟合与内部录制级校准。每个源域有 192 条拟合和 64 条校准查询。端到端两个 VLM 均冻结，核验器 161,089 参数。源内选模按相同的五视图与 1,536 步预算。Union 结果单独报告。",
              "",
              *table(("方向","G0 · 官方 Acc@25 / Acc@50 / mIoU","G5 · 官方 Acc@25 / Acc@50 / mIoU"),[
                   row(" → ".join(NAMES[p] for p in k.split("->")),metric(v),metric(typed["G5"]["directions"][k]))
                   for k,v in typed["G0"]["directions"].items()]+[
                   row("六方向等权平均",metric(typed["G0"]["macro"]),metric(typed["G5"]["macro"]))]),
              "## 额外推理成本",
              "",
              *table(("Mask 请求","缓存数","有效 Mask","模型总耗时，s","平均每个请求，s"),[
                     row(k,v["n"],v["statuses"].get("ok",0),f'{v["duration_s"]:.1f}',f'{v["duration_s"]/v["n"]:.3f}')
                     for k,v in s["segmentation"].items()]),
              "GPU 批耗时包含图片读取、文本生成和像素解码。几何的并行工作进程计时另见结构化结果，端到端单查询延迟未测。",
              "",
              "[完整结果](results.json) · [目标预测与模型封存哈希](release-seal.json) · [Mask 运行清单](mask-seal.json)",
              ""]
    return lines


def findings(d, s):
    pool = s["metrics"]["official"]
    g0,g2,g3,g5 = (pool[a]["pooled"] for a in ("G0-union","G2","G3","G5-union"))
    effect = s["paired"]["G3 minus G0-union"]
    quad = pool["G3"]["platform"]["quad"]["miou"] - pool["G0-union"]["platform"]["quad"]["miou"]
    transfers = s["strict_cross"]["official"]
    return [
        f"- G1 的标注框内点云支持将候选 Oracle mIoU 提高 {d['metrics']['official']['g1']['pooled']['miou']-d['metrics']['official']['g0']['pooled']['miou']:+.2f} pp，指向物理支持提取的改善空间。",
        f"- 目标 Mask 直连构框使 mIoU 变化 {g2['miou']-g0['miou']:+.2f} pp，在成功构框的子集上也下降。G5 匹配训练后 mIoU 为 {g5['miou']:.2f}%，六个单源迁移方向的 mIoU 均下降，宏平均从 {transfers['G0']['macro']['miou']:.2f}% 变为 {transfers['G5']['macro']['miou']:.2f}%。",
        f"- 地面 Mask 单独使用时，Acc@50 变化 {g3['acc50']-g0['acc50']:+.2f} pp，录制级 95% CI 为 {ci(effect['acc50'])} pp。mIoU 变化 {g3['miou']-g0['miou']:+.2f} pp，95% CI 为 {ci(effect['miou'])} pp，主要来自 Quad 的 {quad:+.2f} pp。地面 Mask 只做了 Union 核验器对照，独立录制与单源泛化待验证。",
        "- 本轮使用冻结 WeVisOne-VL-2B、原始表达和首个 Mask，结论适用于这一设置。正式登记沿用 F。",
        "",
    ]


def main():
    d = load("g1-results.json")
    parts = oracle(d)
    copyfile(OUT/"g1-results.json",HERE/"g1-results.json")
    if (OUT/"release-seal.json").is_file():
        result = load("results.json")
        parts[4:4] = findings(d,result)
        parts += real_masks(result)
        for name in ("results.json","release-seal.json","lock.json"):
            copyfile(OUT/name,HERE/name)
        copyfile(OUT/"masks/seal.json",HERE/"mask-seal.json")
    else:
        parts += ["## G2–G5 运行状态","",
                  "本次发布包含已完成的 G0 和 G1。稠密 Mask 的 3EED 推理及 G2–G5 评估仍在执行。",""]
    parts += ["[复现方式](README.md) · [G1 完整统计](g1-results.json) · "
              "[WeVisOne-VL 作者代码](https://github.com/Tencent/WeVisOne-VL) · "
              "[官方 2B 权重](https://huggingface.co/tencent/WeVisOne-VL-2B/tree/fcf8c8ca7fa481b514005ef591c8b72bed39618a)",""]
    (HERE/"REPORT_ZH.md").write_text("\n".join(parts),encoding="utf-8")


if __name__=="__main__":
    main()
