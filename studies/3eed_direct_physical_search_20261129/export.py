"""Export Direct Search results and the release hashes."""
from importlib.metadata import version
import platform

from study import HERE, KINDS, PLATFORMS, PROTOCOL, RUN, digest, lock, read, write

LABELS = dict(direct="Direct Search", shared_extent="Shared Extent")
TARGET = dict(waymo="Vehicle", drone="Drone", quad="Quadruped", pooled="合并")
METHODS = ("shared_extent", "direct")


def table(data):
    out = ["| 平台 | 方法 | Acc@25 | Acc@50 | 最终 mIoU | Oracle mIoU | Oracle − 最终 |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for p in (*PLATFORMS, "pooled"):
        for a in METHODS:
            key = (lambda name: data[a][name]["pooled"] if p == "pooled"
                   else data[a][name]["per_platform"][p])
            pred, oracle = key("selected"), key("oracle")["miou"]
            out.append(f"| {TARGET[p]} | {LABELS[a]} | {pred['acc25']:.2f} | {pred['acc50']:.2f} | "
                       f"{pred['miou']:.2f} | {oracle:.2f} | {oracle-pred['miou']:.2f} |")
    return out


def coverage(search):
    out = ["| 平台 | 执行网格搜索 | 候选均值 | 候选最多 | 网格超出 512 中心上限 | 最佳框物理分为零 | 无地面 | 无回波 | 缺三维输出 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for p, row in search.items():
        route = row["routes"]
        out.append(f"| {TARGET[p]} | {row['search_n']:,} | {row['mean_candidates']:.1f} | "
                   f"{row['max_candidates']:,} | {row['cap_n']:,} | {row['zero_physics']:,} | "
                   f"{route.get('no_ground',0):,} | {route.get('no_returns',0):,} | "
                   f"{route.get('missing_3d',0):,} |")
    return out


def runtime(stats):
    out = ["| 平台 | Shared Extent 几何 P50 / P90 | Direct 几何 P50 / P90 | Direct 候选投影与射线评分 P50 |",
           "| --- | ---: | ---: | ---: |"]
    for p, row in stats["measurements"].items():
        cells = [f"{row[k]['p50_ms']:.2f} / {row[k]['p90_ms']:.2f}" for k in METHODS]
        out.append(f"| {TARGET[p]} | " + " | ".join(cells) + f" | {row['direct_scoring']['p50_ms']:.2f} |")
    return out


def report():
    pins = lock()
    result = read(RUN / "results.json")
    timing = read(RUN / "timing.json")
    assert result["data_lock"] == timing["data_lock"] == digest(RUN / "lock.json")
    assert result["sealed_before_scoring"] and result["query_total"] == 9694 and timing["queries"] == 120
    data = result["evaluation"]
    difference = {}
    for name in ("selected", "oracle"):
        difference[name] = data["official"]["direct"][name]["pooled"]["miou"] - (
            data["official"]["shared_extent"][name]["pooled"]["miou"])
    mean_candidates = sum(r["n_candidates"] for r in result["search"].values()) / result["query_total"]
    lines = [
        "# Direct Physical Box Search · 3EED 结构对照", "",
        "用现有 RANSAC 地面和冻结 Qwen 的二维窗口、尺寸及朝向直接构造接地三维框。在原始 LiDAR 水平坐标中搜索中心，用投影 IoU 与真实射线首交一致性的乘积选框。每个框只需地面高度、尺寸、位置和朝向。整项实验未训练模型，未新增 Qwen 调用，预测封存后才读取验证标签。",
        "",
        "评估使用历史已曝光的 9,694 条公开 3EED Val 查询。Vehicle 3,782，Drone 2,984，Quadruped 2,928。Vehicle 官方清单有 4 段 Val 未随公开包提供。Shared Extent 使用原封存 Union 核验器结果和原候选 Oracle，已逐条核对查询标识与视角。",
        "", "## 官方 3EED 结果", "",
        "最终和 Oracle 使用同一分母。Oracle 从直接搜索的全部有效投影候选中取最高真值 IoU，仅用于离线评估。两种方法的候选预算不同。表内指标单位为 %，最后一列为百分点。",
        "", *table(data["official"]), "",
        f"与 Shared Extent 相比，Direct 的合并最终 mIoU 变化为 {difference['selected']:+.2f} 个百分点，"
        f"候选 Oracle 变化为 {difference['oracle']:+.2f} 个百分点。",
        "",
        "Drone 和 Quad 的候选 Oracle 分别比 Shared Extent 高 12.80 和 10.19 个百分点，Vehicle 低 0.69 个百分点。Direct 在三个平台选出框的最终 mIoU 都低于对照，合并 Oracle 与最终预测之间相差 16.77 个百分点。",
        "",
        f"每条查询平均生成 {mean_candidates:,.0f} 个候选，Shared Extent 约有 10 个。当前结果表明较密的直接网格可以覆盖质量更高的几何解释，简单乘积分数还难以从中选出好框。Oracle 差距包含预算差异。",
        "", "## 有向 3D IoU 补充", "", *table(data["oriented"]),
        "", "## 搜索覆盖与成本", "",
        *coverage(result["search"]), "",
        "计时使用三个平台各 40 条固定查询，单进程 CPU 交替执行比较。单位为毫秒。Direct 包含投影和物理搜索评分，Shared Extent 包含其完整几何候选构造。两者均排除 Qwen 和 Verifier。",
        "", *runtime(timing),
        "", "## 固定实现", "",
        "底面放在水平中心对应的地面高度。姿态用 Qwen 直立化的 yaw 和加 90° 的 yaw。尺寸采用 Qwen 原始轴长和直立外包轴长。用 Qwen 窗口内 4 像素栅格最近回波生成水平网格，最多保留 512 个被回波覆盖最多的中心。网格步长取较短水平先验的四分之一，再限制在 0.15–0.50 m。",
        "",
        "物理评分最多使用 128 条确定性采样射线，误差尺度固定为 0.30 m，未命中记零。得分相同优先二维投影分数。若缺可用二维窗、地面、回波或有效投影候选，回退到 Qwen 直立框。缺三维读出计零。方法未采用实例聚类、PCA、观测等价投影或核验网络。",
        "",
        "网格和物理评分共享 Qwen 窗内的回波。该评分是搜索目标，结果没有独立射线等价审计。Oracle 只衡量这套接地约束、Qwen 姿态与尺寸先验、有限网格和固定预算实际生成的候选。",
        "",
        "预检覆盖三平台 36 条未读标签的输入，逐个核对接地公式和冻结二维投影算子。向量化首交与原逐框首交一致。评分的保守快速排除在 24 组合成候选上与原评价脚本核对。",
        "", "## 复现", "", "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "study=studies/3eed_direct_physical_search_20261129",
        "../.venv/bin/python -u $study/study.py predict --workers 14",
        "../.venv/bin/python -u $study/study.py score --workers 16",
        "../.venv/bin/python -u $study/study.py timing",
        "../.venv/bin/python -u $study/export.py",
        "```", "",
        "[实验协议](PROTOCOL.json) · [冻结论文基线](../3eed_shared_extent_table2_20261129/REPORT_ZH.md) · "
        "[候选 Oracle 来源](../3eed_ground_voxel_20261129/REPORT_ZH.md) · [聚合结果](results.json) · "
        "[计时](timing.json) · [封存回执](release-seal.json)"
    ]
    (RUN / "REPORT_ZH.md").write_text("\n".join(lines) + "\n")
    write(RUN / "release-seal.json", dict(protocol=digest(PROTOCOL), pins=pins, prediction_seals=result["predictions"],
          code={p.name:digest(p) for p in sorted(HERE.glob("*.py"))},
          outputs={k:digest(RUN / k) for k in ("results.json", "timing.json", "REPORT_ZH.md")},
          software={"python":platform.python_version(), **{k:version(k) for k in ("numpy", "scipy", "torch")}}))
    print("Report exported and sealed", flush=True)


if __name__ == "__main__":
    report()
