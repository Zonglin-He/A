"""Summarize sealed measurements without publishing point clouds or per-query boxes."""
import json
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2]/"runs/3eed-h-patch-ground-20261130"
SHORT = dict(waymo="Vehicle",drone="Drone",quad="Quad")
ARMS = dict(H0="H0 · F6",H1="H1 · Qwen Patch 地面",H2="H2 · 稠密地面 Mask")
METRICS = ("acc25","acc50","miou")


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def row(*cells):
    return "| "+" | ".join(map(str,cells))+" |"


def table(columns, rows):
    return [row(*columns),row(*(["---"]*len(columns))),*rows,""]


def triplet(values):
    return " / ".join(f"{values[m]:.2f}" for m in METRICS)


def interval(values):
    return f"[{values[0]:+.2f}, {values[1]:+.2f}]"


def summarize(run):
    official = run["metrics"]["official"]
    oriented = run["metrics"]["oriented"]
    by = official["by_source"]
    cross = official["cross"]
    changed = {
        "Union":lambda a:by[a]["union"]["pooled"],
        "六方向宏平均":lambda a:cross[a]["macro"],
    }
    pooled = {a:by[a]["union"]["pooled"] for a in ARMS}
    oracle = {a:by[a]["oracle"]["pooled"]["miou"] for a in ARMS}
    fit_count = sum(m["h1_ground"] for m in run["audit"].values())
    quad_gain = by["H2"]["union"]["platform"]["quad"]["miou"] - by["H0"]["union"]["platform"]["quad"]["miou"]
    outcomes = [
        f"- H1 在 {fit_count}/{pooled['H1']['n']} 条查询上成功使用新拟合。Union mIoU 变化 {pooled['H1']['miou']-pooled['H0']['miou']:+.2f} pp，候选 Oracle 变化 {oracle['H1']-oracle['H0']:+.2f} pp。Oracle 与最终预测的 mIoU 差距从 {oracle['H0']-pooled['H0']['miou']:.2f} pp 变为 {oracle['H1']-pooled['H1']['miou']:.2f} pp。",
        f"- H2 将单源六方向宏平均 Acc@50 提高 {cross['H2']['macro']['acc50']-cross['H0']['macro']['acc50']:+.2f} pp，95% CI 为 {interval(official['contrast']['cross']['H2-H0']['acc50'])} pp。Union mIoU 增益主要集中在 Quad（{quad_gain:+.2f} pp）。这些录制内的结果支持保留 H0 作为单模型对照。",
        "",
    ]
    headline = []
    for a,b in (("H1","H0"),("H2","H0"),("H1","H2")):
        for heading,name in (("Union","union"),("六方向宏平均","cross")):
            collect = changed[heading]
            delta = {m:collect(a)[m]-collect(b)[m] for m in METRICS}
            values = official["contrast"][name][f"{a}-{b}"]
            headline.append(row(f"{a} − {b}",heading,*(f"{delta[m]:+.2f} {interval(values[m])}" for m in METRICS)))
    basic = [
        "# H · 冻结 Qwen Patch 的地面响应",
        "",
        "使用 576 条原 3EED Val 查询，每平台 192 条。H0 复放 F6，H1 使用冻结 Qwen 的 Patch 地面响应，H2 复放 G3 的稠密地面 Mask 对照。三组使用相同的 Qwen 2D 框和 3D 先验、全有效投影回波与共享物理证据，沿用原有场景采样、几何构框与排序。每一源训练设置内使用同一个已训练的 ExtentAttention 权重。",
        "",
        *outcomes,
        "H1 对 Qwen 原有地面标记分别建立归一化视觉原型。保留与最接近地面原型相似度达到图像中位数、并胜过可用的非地面原型的 Patch，原始标记始终保留。非地面原型来自原几何地面上方 0.60 m 以上的最小网格点。用投影到这些 Patch 的真实 LiDAR 观测运行原有加权地面拟合。拟合失败时复用 H0。H1 复用已缓存的标记与视觉张量，本轮新增模型调用及核验器训练均为零。",
        "",
        "## 官方 3EED · Union 核验器",
        "",
        "各格依次为 Acc@25 / Acc@50 / mIoU，单位 %。有向 mIoU 为相同选框的补充评分。",
        "",
        *table(("变体","合并","Vehicle","Drone","Quad","Oracle mIoU","有向 mIoU"),
               [row(label,triplet(by[a]["union"]["pooled"]),
                    *(triplet(by[a]["union"]["platform"][p]) for p in SHORT),
                    f"{by[a]['oracle']['pooled']['miou']:.2f}%",
                    f"{oriented['by_source'][a]['union']['pooled']['miou']:.2f}%")
                for a,label in ARMS.items()]),
        "## 六个单源跨平台迁移方向",
        "",
        "沿用 G 中分别在对应平台官方 Train 子集上训练的三个 G0 核验器。目标平台样本未参与这些核验器的训练与录制级校准。",
        "",
        *table(("方向",*ARMS.values()),
               [row(" → ".join(SHORT[p] for p in k.split("->")),*(triplet(cross[a]["directions"][k]) for a in ARMS))
                for k in cross["H0"]["directions"]]+[row("六方向等权宏平均",*(triplet(cross[a]["macro"]) for a in ARMS))]),
        "## 配对效果",
        "",
        "下表为差值与 95% 录制级 Bootstrap 区间，单位 pp。宏平均内每个目标平台的两个源模型共享同一次目标录制重采样。",
        "",
        *table(("对照","范围","Acc@25","Acc@50","mIoU"),headline),
        "## 地面证据覆盖",
        "",
        *table(("平台","H1 有标记可尝试","H1 新拟合生效","H2 新拟合生效","H1 生效场景 Patch 占比中位数",
                "H1 生效场景支持网格数中位数"),
               [row(SHORT[p],f"{m['h1_marked']}/{m['n']}",f"{m['h1_ground']}/{m['n']}",f"{m['h2_ground']}/{m['n']}",
                    f"{m['medians']['patch_fraction']*100:.1f}%" if m["medians"] else "—",
                    f"{m['medians']['low_cells']:.0f}" if m["medians"] else "—") for p,m in run["audit"].items()]),
        "覆盖量用于描述地面拟合可用性。当前没有稠密地面真值。Val 已经参与开发，Vehicle、Drone 和 Quad 分别包含 93、2 和 3 段验证录制。H2 是外部稠密地面对照，正式方法 F 的登记维持原样。",
        "",
        "[结构化结果](results.json) · [复现命令](README.md) · [冻结协议](PROTOCOL.json) · [G3 前序报告](../3eed_f_mask_evidence_20261130/REPORT_ZH.md)",
        "",
    ]
    return "\n".join(basic)


def main():
    seal = json.loads((RUN/"release-seal.json").read_text())
    assert sha(RUN/"results.json") == seal["result"] and sha(RUN/"lock.json") == seal["lock"]
    for p,h in seal["predictions"].items():
        assert sha(RUN/"predictions"/f"{p}.seal.json") == h
    result = json.loads((RUN/"results.json").read_text())
    (HERE/"REPORT_ZH.md").write_text(summarize(result),encoding="utf-8")
    for name in ("results.json","lock.json","release-seal.json"):
        copyfile(RUN/name,HERE/name)


if __name__ == "__main__":
    main()
