"""Build the public report from the fully sealed direct-ground experiment."""
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2]/"runs/3eed-i-seed-ground-20261130"
NAMES = dict(waymo="Vehicle",drone="Drone",quad="Quad")
LABELS = dict(I0="I0 · F6",I1="I1 · Qwen 种子＋局部中位数",I2="I2 · 纯几何回退对照")
METRICS = ("acc25","acc50","miou")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def row(*items):
    return "| "+" | ".join(map(str,items))+" |"


def table(headers,rows):
    return [row(*headers),row(*(["---"]*len(headers))),*rows,""]


def metrics(stats):
    return " / ".join(f"{stats[key]:.2f}" for key in METRICS)


def interval(values):
    return "["+", ".join(f"{v:+.2f}" for v in values)+"]"


def document(data):
    official = data["metrics"]["official"]
    oriented = data["metrics"]["oriented"]
    by = official["by_source"]
    cross = official["cross"]
    union = {a:v["union"]["pooled"] for a,v in by.items()}
    audit = data["audit"]
    local_queries = sum(v["with_local_anchors"] for v in audit.values())
    n_sites = sum(v["anchors"] for v in audit.values())
    local_sites = sum(v["local"] for v in audit.values())
    fitted = sum(v["plane_fits"] for v in audit.values())
    attempted = sum(v["attempted"] for v in audit.values())
    effects = []
    for a,b in (("I1","I0"),("I1","I2"),("I2","I0")):
        for scope,key,groups in (("Union","union",union),("六方向宏平均","cross",{k:v["macro"] for k,v in cross.items()})):
            bounds = official["contrast"][key][f"{a}-{b}"]
            effects.append(row(f"{a} − {b}",scope,*(f"{groups[a][k]-groups[b][k]:+.2f} {interval(bounds[k])}" for k in METRICS)))
    return "\n".join([
        "# I · 原始 Qwen 地面种子与局部高度",
        "",
        "沿用 576 条 3EED Val 查询，每个平台 192 条。三组共用冻结的 Qwen3‑VL‑4B 读出及每个训练设置的原 ExtentAttention 权重。I0 复放 F6，I1 直接使用稀疏地面标记，I2 在所有位置使用 I1 的原几何回退。无新增模型调用、核验器训练或外部 VLM。",
        "",
        f"- I1 有 {local_queries}/576 条查询在至少一个参考框中心采用了局部高度，共 {local_sites}/{n_sites} 次参考框锚定命中。地面流程在 {attempted} 条查询被调用，其中 {fitted} 条仍触发了全局几何平面拟合。",
        f"- I1 的 Union mIoU 为 {union['I1']['miou']:.2f}%。对 I0 的变化为 {union['I1']['miou']-union['I0']['miou']:+.2f} pp，对 I2 的变化为 {union['I1']['miou']-union['I2']['miou']:+.2f} pp。",
        "",
        "## 地面计算",
        "",
        "将标记坐标映射至同一原生 Patch 网格，以完整标定投影中的实测回波组成稀疏地面集。查询位置满足五个最近 XY 邻居均在 3 m 内且高度的中位绝对偏差不超过 0.20 m 时取这些点的高度中位数。其他位置调用原几何平面，高度估计失效的候选保持观测下界。前景阈值为原 0.20 m。每个参考框在原构造器给出的水平中心上查地面，底面取观测下界与地面高度的较小值。",
        "",
        "观测使用全部有效投影回波，图结构的场景点采样沿用 F6。I1 与 I2 不执行 Patch 原型传播、加权 RANSAC 或 IRLS。I1 几何回退仍可触发普通 RANSAC。完整对照在 GPU 上精确重放 I0 的四组选框索引。",
        "",
        "## Union 与候选质量",
        "",
        "各格依次为 Acc@25 / Acc@50 / mIoU，单位 %。有向 mIoU 使用相同预测框。",
        "",
        *table(("版本","合并","Vehicle","Drone","Quad","Oracle mIoU","有向 mIoU"),
               [row(label,metrics(union[a]),*(metrics(by[a]["union"]["platform"][p]) for p in NAMES),
                    f"{by[a]['oracle']['pooled']['miou']:.2f}%",f"{oriented['by_source'][a]['union']['pooled']['miou']:.2f}%")
                for a,label in LABELS.items()]),
        "## 单源跨平台",
        "",
        *table(("方向",*LABELS.values()),
               [row(" → ".join(NAMES[p] for p in k.split("->")),*(metrics(cross[a]["directions"][k]) for a in LABELS))
                for k in cross["I0"]["directions"]]+[row("六方向等权宏平均",*(metrics(cross[a]["macro"]) for a in LABELS))]),
        "## 录制级配对统计",
        "",
        "各格为估计差值及录制级配对 95% Bootstrap 区间，单位 pp。六方向宏平均共享每个目标录制的两个源模型的重采样索引。",
        "",
        *table(("对照","范围","Acc@25","Acc@50","mIoU"),effects),
        "## 实际覆盖与几何回退",
        "",
        *table(("平台","有地面回波","至少五回波","局部前景判定生效的查询","有局部参考框锚定","局部锚定次数","全局平面拟合次数"),
               [row(NAMES[p],m["with_points"],m["minimum_points"],m["with_foreground_local"],m["with_local_anchors"],
                    f"{m['local']}/{m['anchors']}",f"{m['plane_fits']}/{m['attempted']}") for p,m in audit.items()]),
        "锚定次数按候选去重前的参考框生成计数。下表只统计 I1 至少一个参考框使用局部高度的表达，各行在同一子集上配对。指标为 Union 核验器的官方 mIoU。",
        "",
        *table(("平台","生效查询","I0","I1","I2"),
               [row(NAMES[p],m["with_local_anchors"],*(f"{m['local_anchor_subset'][a]['miou']:.2f}%" for a in LABELS))
                for p,m in audit.items() if m["with_local_anchors"]]),
        "本轮 Val 录制数为 Vehicle 93 段、Drone 2 段和 Quad 3 段。这些录制已用于项目开发，覆盖率描述算法调用，地面本身缺乏稠密真值。所有目标预测在标签评分前封存。正式 F 维持原登记。",
        "",
        "[机器可读结果](results.json) · [复现命令](README.md) · [实验协议](PROTOCOL.json) · [封存哈希](release-seal.json)",
        ""
    ])


def main():
    release = json.loads((RUN/"release-seal.json").read_text())
    assert digest(RUN/"results.json")==release["result"] and digest(RUN/"lock.json")==release["lock"]
    for p,value in release["predictions"].items():
        assert digest(RUN/"predictions"/f"{p}.seal.json")==value
    result = json.loads((RUN/"results.json").read_text())
    (HERE/"REPORT_ZH.md").write_text(document(result),encoding="utf-8")
    for name in ("results.json","lock.json","release-seal.json"):
        copyfile(RUN/name,HERE/name)


if __name__=="__main__":
    main()
