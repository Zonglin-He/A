"""Export paper figures from the sealed D4 promotion and comparison runs."""
from pathlib import Path
from statistics import median

from core_ablation import CONTROLS, RUN, base, plan
from module_ablation import OUT as MODULES, lock as module_lock
from run_qwen_3eed import D4_REGISTRATION

HERE = Path(__file__).resolve().parent
NAMES = dict(waymo="Vehicle", drone="Drone", quad="Quadruped")
METRICS = ("acc25", "acc50", "miou")


def fmt(r):
    return " / ".join(f"{r[k]:.2f}" for k in METRICS)


def report():
    pin = plan()
    results = base.read(RUN / "core-results.json")
    seal = base.read(RUN / "core-seal.json")
    assert seal["result"] == base.digest(RUN / "core-results.json")
    assert seal["plan"] == base.digest(RUN / "plan.json")
    assert pin["registration"] == base.digest(D4_REGISTRATION)
    stats = results["metrics"]["official"]
    module_lock()
    module_seal = base.read(MODULES / "release-seal.json")
    assert module_seal["plan"] == base.digest(MODULES / "plan.json")
    assert module_seal["result"] == base.digest(MODULES / "results.json")
    modules = base.read(MODULES / "results.json")["metrics"]["official"]
    assert modules["pooled"]["D4"] == stats["pooled"]["D4"]
    mono = base.read(RUN / "mono-results.json")
    assert mono["prediction_seal"]["registration"] == pin["registration"]
    assert mono["prediction_seal"]["payload"] == base.digest(RUN / "mono-predictions.json")
    timing = base.read(RUN / "cli-receipt.json")
    assert timing["online_method"] == base.read(D4_REGISTRATION)["method"]
    assert timing["query_count"] == 12 and timing["qwen_readouts"] == 24
    ground = base.read(CONTROLS / "results.json")
    assert ground["metrics"]["official"]["pooled"]["D4"] == stats["pooled"]["D4"]
    lines = [
        "# D4 论文主方法与实验",
        "",
        "默认 `predict` 已切换到 D4。正式入口在全部 9,694 条可用 3EED Val 查询上逐框复现 D4。",
        "以下结果单位为百分比，单元格依次为 Acc@25 / Acc@50 / mIoU。",
        "",
        "## 3EED 主结果",
        "",
        "| 平台 | 查询数 | Frozen Qwen3-VL-4B · RGB | D4 · RGB + LiDAR |",
        "| --- | ---: | ---: | ---: |",
    ]
    for p, scores in stats["platform"].items():
        lines.append(f"| {NAMES[p]} | {results['counts'][p]:,} | {fmt(scores['frozen_qwen'])} | {fmt(scores['D4'])} |")
    lines.append(f"| 查询加权 | {sum(results['counts'].values()):,} | "
                 f"{fmt(stats['pooled']['frozen_qwen'])} | {fmt(stats['pooled']['D4'])} |")
    lines += [
        "",
        "使用 3EED single-object 官方评价器。两行均使用相同的冻结 Qwen 三维读出，D4 额外使用标定后的实测 LiDAR 回波。",
        "公开 Val 有项目研发曝光，且覆盖发布包内可用查询。",
        "",
        "## 模块消融",
        "",
        "| 设置 | 官方 Acc@25 / Acc@50 / mIoU | 相对 D4 的官方 mIoU（pp，录制级 95% CI） |",
        "| --- | ---: | ---: |",
    ]
    for arm, name in (("D4", "D4"), ("all_roi", "移除物理目标选择"),
                      ("no_amodal_fit", "移除观测约束完整框拟合")):
        row = modules["pooled"][arm]
        if arm == "D4":
            diff = "—"
        else:
            low, high = modules["paired"][arm]["pooled"]["miou"]
            diff = f"{row['miou']-modules['pooled']['D4']['miou']:+.2f} [{low:+.2f}, {high:+.2f}]"
        lines.append(f"| {name} | {fmt(row)} | {diff} |")
    lines += [
        "",
        "移除物理目标选择时，跳过深度窗，直接把二维框内全部有效回波交给完整的拟合模块。",
        "移除拟合时，仍选取同一深度窗，以其支持点的三维分量中位数放置 Qwen 原始尺寸和朝向，直接输出三维框。",
        "",
        "两组均使用相同的冻结 Qwen 读出与全部 9,694 条可用查询。分平台和有向指标见[模块消融数据](module-results.json)。",
        "",
        "## 在线效率",
        "",
        f"{timing['gpu']} 上使用 12 条已有烟测输入，每个平台 4 条。在线默认入口实际加载冻结模型，"
        "执行 24 项目标读出，按 6 批提交给同一模型。可训练参数与训练步数均为零。",
        "",
        f"- 冷启动（权重校验与加载）为 {timing['model_start_seconds'][0]:.2f} 秒。",
        f"- 完整 CLI 耗时 {timing['seconds_including_model_load']:.2f} 秒，包含冷启动、全部生成及几何阶段。",
        f"- 跳过首批后，剩余 5 批的 Qwen 读出中位数为 {median(timing['qwen_seconds'][1:]):.2f} 秒/批，"
        f"每批 2 条查询。首批后的几何单查询中位数为 {1e3*median(timing['geometry_seconds'][2:]):.2f} 毫秒。",
        f"- PyTorch 峰值已分配显存为 {timing['peak_gpu_bytes']/2**30:.2f} GiB。",
        "",
        "这些耗时来自在线入口验收面板。",
        "",
        "## 外部迁移",
        "",
        "使用现有 Mono3DRefer Test 与 KITTI Object Velodyne 的配对子集，每帧一条缓存表达。"
        "同一冻结 D4 使用既有相机标定适配，评估有向三维 IoU。",
        "",
        "| 子集 | 查询 / 录制 | Frozen Qwen3-VL-4B | D4 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, name in (("paired_panel", "配对面板"), ("recording_filtered_subset", "录制过滤子集")):
        r = mono["results"][key]
        lines.append(f"| {name} | {r['queries']} / {r['recordings']} | "
                     f"{fmt(r['scores']['frozen_qwen'])} | {fmt(r['scores']['D4'])} |")
    lines += [
        "",
        "两个子集均已有项目曝光。迁移时算法参数保持冻结，仍需在独立录制上验证。",
        "RGB 与额外配对的真实 LiDAR 是本实验的输入条件。 [Mono3DVG / Mono3DRefer](https://ojs.aaai.org/index.php/AAAI/article/view/28525)",
        "",
        "## 已发表同行方法的协议核对",
        "",
        "| 方法 | 已发表实验的输入与数据 | 当前可比性 |",
        "| --- | --- | --- |",
        "| SeeGround | 将室内 3D 场景渲染为图像，在 ScanRefer 与 Nr3D 评估。 [CVPR 2025](https://seeground.github.io/) | 需同查询 3EED 重评及场景输入适配 |",
        "| VLM-Grounder | 多帧图像序列与多视角投影，在 ScanRefer 与 Nr3D 评估。 [CoRL 论文](https://proceedings.mlr.press/v270/xu25c.html) | 多视角输入，需另设输入协议 |",
        "| Z3D | 使用多视图输入重建室内场景，在 ScanRefer 与 Nr3D 评估。 [ACL 2026](https://aclanthology.org/2026.acl-short.13/) | 需多视角与对应坐标协议 |",
        "",
        "同查询主表当前覆盖 Frozen Qwen 和 D4。已发表同行方法的同协议数值和新录制结果待补。",
        "",
        "[方法公式](METHOD_ZH.md) · [登记](../../QWEN_D4_METHOD.json) · [复现命令](README.md)",
        "",
    ]
    (HERE / "REPORT_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    for name in ("core-results.json", "core-seal.json", "mono-results.json", "cli-receipt.json"):
        (HERE / name).write_bytes((RUN / name).read_bytes())
    for src, name in (("results.json", "module-results.json"), ("release-seal.json", "module-seal.json")):
        (HERE / name).write_bytes((MODULES / src).read_bytes())


if __name__ == "__main__":
    report()
