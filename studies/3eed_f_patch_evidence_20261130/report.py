"""Export the frozen experiment, with explicit comparison and latency scopes."""
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[2]/"runs/3eed-f-patch-evidence-20261130"
ARMS={"F0":"冻结 F 前端","F1":"全部有效回波","F2":"全部回波＋共享","F3":"Patch 对齐检查",
      "F4":"语义地面","F5":"视觉几何区域","F6":"视觉核验器"}
PLATFORMS={"waymo":"Vehicle","drone":"Drone","quad":"Quad"}
KEYS=("acc25","acc50","miou")


def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def values(x):return " / ".join(f"{x[k]:.2f}" for k in KEYS)
def table(cols,rows):return "\n".join("| "+" | ".join(map(str,r))+" |" for r in (cols,["---"]*len(cols),*rows))


def report():
    agg=read(RUN/"results.json")
    seal=read(RUN/"release-seal.json")
    assert seal['result']==digest(RUN/"results.json") and seal['lock']==digest(RUN/"lock.json")
    for k,h in read(RUN/"lock.json")["codes"].items():assert digest(HERE/k)==h
    vision=read(RUN/"vision-timing.json")
    assert vision["panel"]==digest(RUN/"panel-seal.json") and vision["code"]==digest(HERE/"benchmark_vision.py")
    m=agg["metrics"]["official"]
    evidence=agg["evidence"]
    recall=agg["support_recall_proxy"]
    record=agg["panel"]["recordings"]
    timing=agg["timing"]["serial_geometry_features"]
    d=agg["vision"]
    parts=["# F · Patch–LiDAR 物理证据提取",
           "比较 F0–F6 对候选质量、支持区域和最终定位的影响。目标面板为 3EED 可用 Val 的 576 条查询，每平台 192 条。Train 拟合 576 条，Train 内部校准 192 条，三组录制互斥且各组的 RGB 内容哈希无交集。按录制轮转及固定表达哈希抽样，每录制帧目录最多一条。本次 Val 已有研发曝光。",
           "- 全回波与共享的 F2 比 F1 多找回 1.04 pp 的实例支持代理，匹配 mIoU 下降 0.08 pp。F3 在全部可比的 571 条记录上对齐旧视觉网格，候选与排序逐项沿用 F2。\n"
           "- F4 加权地面在 120/576 条查询生效，匹配 mIoU 提高 0.21 pp，区间跨零。F5 在 F4 上的 mIoU 只增加 0.01 pp，Oracle 与实例召回代理点估计下降。\n"
           "- 匹配的 F6 获得 35.86% mIoU，比匹配的 F0 高 0.45 pp，95% CI 为 [−0.006, +0.972] pp。F6 与 F5 共用候选池，视觉核验器新增的收益为 0.18 pp，95% CI 为 [−0.06, +0.43] pp。全链路仍缺独立确认，正式登记仍使用 F。",
           table(["平台","训练录制","校准录制","验证录制"],[(name,*(record[p][k] for k in ("train","calibration","val"))) for p,name in PLATFORMS.items()]),
           "## Official 3EED",
           "每格依次为 Acc@25 / Acc@50 / mIoU（%）。Oracle 对共同候选池离线使用真值。原 F 核验器直接读取各组原有几何特征；匹配组在相同源域面板与五视图上拟合。F3 只增加对应关系，输出及权重等同 F2。F6 冻结时视觉增量为零。",
           table(["变体","原 F 核验器","匹配训练","候选 Oracle mIoU","正确实例召回代理"],
                 [(f"{a} · {name}",values(m[a]["frozen"]["pooled"]),values(m[a]["matched"]["pooled"]),
                   f"{m[a]['oracle']['pooled']['miou']:.2f}%",f"{sum(recall[a].values())/len(PLATFORMS):.2f}%") for a,name in ARMS.items()]),
           "## 相邻构造对照",
           "差值为 mIoU 百分点。区间按录制配对重采样 10,000 次。Drone 与 Quad 独立 Val 录制数较少，区间反映当前面板内的录制差异。",
           table(["相邻对照","冻结核验器变化","匹配核验器变化（95% CI）","Oracle 变化"],
                 [(f"{a} − {b}",f"{m[a]['frozen']['pooled']['miou']-m[b]['frozen']['pooled']['miou']:+.2f}",
                   f"{m[a]['matched']['pooled']['miou']-m[b]['matched']['pooled']['miou']:+.2f} {fmt(agg['paired']['matched'][a+'-'+b]['miou'])}",
                   f"{m[a]['oracle']['pooled']['miou']-m[b]['oracle']['pooled']['miou']:+.2f}")
                  for b,a in (("F0","F1"),("F1","F2"),("F3","F4"),("F4","F5"),("F5","F6"))]),
           "## 分平台",
           table(["变体",*PLATFORMS.values(),"实例召回代理 · V / D / Q"],[(a,*(values(m[a]["matched"]["platform"][p]) for p in PLATFORMS),
                    ' / '.join(f'{recall[a][p]:.2f}' for p in PLATFORMS)) for a in ARMS]),
           "实例召回按查询判断。至少一个物理候选区域有一半以上的样本点位于标注框内即记成功。它衡量支持是否落在标注范围内，给不出逐点真实实例归属。",
           "## 对齐和地面",
           table(["平台","网格核对一致／有旧网格","全回波投影计数","多回波 Patch 数","落入多回波 Patch 的回波","F4 采用加权地面的查询"],
                 [(name,f"{t.get('grid_matches',0)}/{t.get('grid_checked',0)}",f"{t['returns']:,}",f"{t['multi']:,}",
                   f"{t['points_in_multi']:,}",f"{evidence[p]['ground_used']}/192") for p,name in PLATFORMS.items() for t in (evidence[p]["alignment"],)]),
           f"视觉缓存共 {d['images']:,} 张不同的 RGB 图像，逐张同一次冻结 Qwen 前向获取 Patch 和稀疏地面点。解析状态为 {d['statuses']}。预处理后的 Patch 边长为 16 px，使用 1,024 维未合并视觉表征。标定投影保留一个 Patch 内的多个回波。F4 对 Qwen 地面点所在的 Patch 建原型，按视觉相似度及像素距离计算权重，权重用于 LiDAR RANSAC 和稳健加权最小二乘。无可靠拟合的场景回退到几何地面。没有稠密地面真值，采用率只衡量可用性。",
           "F5 只改可投影观测之间的 8-NN 边，倍率为 $1+0.5(1-\\cos)$。树的合并阈值仍承担原实现中的回波关联半径，因此权重可同时改变合并顺序和回波关联。F6 以首次二维框的内外 Patch 原型形成粗目标响应，仅添加候选投影的软精度、软召回和软 IoU。原节点 14 维及原边 8 维保留，额外线性投影有 384 个参数，Attention 宽度、深度和损失一致。",
           "## 延迟",
           "下表是每平台 24 条固定哈希样本、单进程暖文件缓存的 CPU 中位耗时，包含几何生成与特征编码。F3 包含回波映射，F6 包含三个视觉特征。Qwen 生成与核验器的统一前向不计入该表。单位 ms。",
           table(["变体",*PLATFORMS.values()],[(a,*(f"{timing[p][a]['median_ms']:.2f}" for p in PLATFORMS)) for a in ARMS]),
           "额外 GPU 计算采用同机器 batch=1，每平台 8 张固定样本。Patch 单独提取是独立实现的加测；若已有 Qwen 前向能够捕获同层张量，则可共享视觉编码。端到端新调度尚未测量。",
           table(["视觉成本",*PLATFORMS.values()],[(label,*(f"{vision['cost'][p][key]['median_ms']:.1f} ms" for p in PLATFORMS))
                    for key,label in (("patch_only","仅 Patch"),("patch_and_ground_prompt","Patch＋稀疏地面点提示"))]),
           "[Qwen 官方模型配置](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/config.json) · [稠密分割相关工作](https://arxiv.org/abs/2605.07141) · [复现方式](README.md) · [完整数值](results.json)"]
    (HERE/"REPORT_ZH.md").write_text("\n\n".join(parts)+"\n",encoding="utf-8")
    for name in ("results.json","release-seal.json","lock.json","panel-seal.json","timing.json","vision-timing.json"):
        shutil.copyfile(RUN/name,HERE/name)
    weights={a:read(RUN/"models"/a/"seal.json") for a in agg["model_receipts"]}
    (HERE/"receipts.json").write_text(json.dumps(dict(models=weights,vision=read(RUN/"vision/seal.json")),separators=(",",":"))+"\n")


def fmt(ci):
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


if __name__=="__main__":report()
