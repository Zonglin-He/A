"""Publish aggregate TF results and the label-blind CLI acceptance receipt."""
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = HERE.parents[2]/"runs/3eed-training-free-20261130"
NAMES = dict(waymo="Vehicle",drone="Drone",quad="Quad")
ARMS = dict(TF0="TF0 · 历史 F（Union）",TF1="TF1 · 原先验参考尺寸",TF2="TF2 · 解析投影",
            TF3="TF3 · 无参数视觉相似度",TF4="TF4 · Oracle 区域（离线）")
METRICS = ("acc25","acc50","miou")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def row(*items):
    return "| "+" | ".join(map(str,items))+" |"


def table(columns,rows):
    return [row(*columns),row(*(["---"]*len(columns))),*rows,""]


def measures(obj):
    return " / ".join(f"{obj[key]:.2f}" for key in METRICS)


def ci(bounds):
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def acceptance():
    folder=RUN/"cli-smoke"
    seal=load(folder/"seal.json")
    opts=load(REPO/"QWEN_TRAINING_FREE_METHOD.json")
    outputs=load(folder/"predictions.json")
    scored=load(RUN/"cli-smoke-metrics.json")
    method=opts["method"]
    assert seal["method_sha256"]==digest(REPO/"QWEN_TRAINING_FREE_METHOD.json")
    assert seal["model_revision"]==opts["model"]["revision"]
    assert seal["arms"]==[method] and not seal["target_labels_read"]
    assert "verifier_checkpoint_sha256" not in seal and opts["trainable_parameters"]==opts["training_steps"]==0
    assert digest(folder/"predictions.json")==seal["predictions_sha256"]
    assert scored["seal_sha256"]==digest(folder/"seal.json") and scored["n"]==seal["descriptions"]==len(outputs)==6
    assert all(set(r["replies"])=={"2d","3d","ground"} and 0<=r["predictions"][method]["candidate_count"]<=2 for r in outputs)
    return dict(n=len(outputs),counts=seal["counts"],model_revision=seal["model_revision"],model_loads=1,
                verifier_checkpoint_loaded=False,prediction_seal=digest(folder/"seal.json"),
                score_sha256=digest(RUN/"cli-smoke-metrics.json"),
                primary_arm=method,ground_status=Counter(r["replies"]["ground"]["status"] for r in outputs),
                routes=Counter(r["predictions"][method]["readout"] for r in outputs),
                candidates=Counter(str(r["predictions"][method]["candidate_count"]) for r in outputs),
                peak_gpu_bytes=seal["peak_gpu_bytes"],seconds=seal["seconds"])


def compose(d,verification):
    official=d["metrics"]["official"]
    oriented=d["metrics"]["oriented"]
    values=official["final"]
    pooled={a:m["pooled"] for a,m in values.items()}
    audit=d["audit"]
    audit_sum=Counter()
    for x in audit.values():
        audit_sum.update(x["totals"])
    deltas=[]
    for k,bounds in official["paired"].items():
        a,b=k.split("-")
        deltas.append(row(f"{a} − {b}",*(f"{pooled[a][m]-pooled[b][m]:+.2f} {ci(bounds[m])}" for m in METRICS)))
    controls=official["tf0_transfer"]
    macro={m:sum(c[m] for c in controls.values())/len(controls) for m in METRICS}
    return "\n".join([
        "# Training-Free Cross-Platform 3D Visual Grounding",
        "",
        "沿用同一批已经曝光的 576 条 3EED Val 查询，Vehicle、Drone、Quad 各 192 条，分别来自 93、2、3 段录制。默认方法为 TF2。任务特定可训练参数和训练步数均为零，同一组规则用于所有目标平台。",
        "",
        f"- 观测约束解析投影将 Acc@50 从 {pooled['TF1']['acc50']:.2f}% 提高到 {pooled['TF2']['acc50']:.2f}%，mIoU 从 {pooled['TF1']['miou']:.2f}% 提高到 {pooled['TF2']['miou']:.2f}%。",
        f"- TF2 相对历史 F 的 mIoU 变化为 {pooled['TF2']['miou']-pooled['TF0']['miou']:+.2f} pp，95% CI 为 {ci(official['paired']['TF2-TF0']['miou'])} pp。历史 F 还使用了不同的物理证据和候选生成协议。",
        f"- TF3 改选了 {audit_sum['appearance_changed']} 条表达。TF4 更换了 {sum(v['oracle_switches'] for v in audit.values())} 条的区域，最终 mIoU 比 TF2 高 {pooled['TF4']['miou']-pooled['TF2']['miou']:.2f} pp。TF4 的真值只用于在封存候选间确定区域。",
        "",
        "## 推理规则",
        "",
        "冻结 Qwen 输出二维窗、三维先验和地面点。以已有原生 Patch 网格绑定地面回波，使用 I1 局部高度和几何回退。三维树采用几何 8-NN 连通性，按窗内回波数平方除以区域总关联回波数排序。没有有效层次区域时依照原深度窗恢复，仍只取一个区域。",
        "",
        "对获胜区域构造 Qwen、PCA 两个参考框并按原轴锚定。把 Qwen 的尺寸投影到保留参考框内实测支持及指定首交点的区间。参考框与收缩框在同一组实测射线上通过首交复核，失败时使用参考框。最终按平均归一化截断首交残差选姿态，未命中射线代价为 1，平局选择 Qwen。",
        "",
        "TF1 保留参考尺寸，复用相同缺省姿态排名。TF3 在前三个区域上用原生 Patch 的余弦相似度给区域分数加权。TF4 基于真值 3D 框内回波的归属代理，在三个封存区域内做离线选择。前三个区域、两种姿态的最大 IoU 作为额外 Oracle 上限。",
        "",
        "## 官方 3EED 结果",
        "",
        "各格含 Acc@25 / Acc@50 / mIoU，单位 %。Oracle 使用对应变体的候选池。TF1–TF3 的候选最多来自一个区域的两个姿态，TF0 是 F 的原候选池。",
        "",
        *table(("变体","合并","Vehicle","Drone","Quad","候选 Oracle mIoU","有向 mIoU"),
               [row(label,measures(pooled[a]),*(measures(values[a]["platform"][p]) for p in NAMES),
                    f"{official['oracle'][a]['pooled']['miou']:.2f}%",f"{oriented['final'][a]['pooled']['miou']:.2f}%")
                for a,label in ARMS.items()]),
        f"将 TF2 的构框规则离线应用到前三个区域，遍历生成的姿态后，额外几何 Oracle mIoU 为 {official['regional_oracle']['pooled']['miou']:.2f}%。",
        "",
        *table(("对照","Acc@25","Acc@50","mIoU"),deltas),
        "差值与录制级配对 95% Bootstrap 区间使用百分点。",
        "",
        "## 历史单源核验器对照",
        "",
        "每个目标平台共享同一个 TF2 结果。下表的不同源设置仅用于复现 TF0 权重选择的历史六方向。",
        "",
        *table(("方向","历史 F 单源","TF2 目标平台"),
               [row(" → ".join(NAMES[p] for p in k.split("->")),measures(v),measures(values["TF2"]["platform"][k.split("->")[1]]))
                for k,v in controls.items()]+[row("等权宏平均",measures(macro),measures(values["TF2"]["macro"]))]),
        "## 前向与观测审计",
        "",
        *table(("平台","层次区域","深度恢复","原生 Qwen 回退","缺失 3D","最大候选数","成功收缩次数","保留首交射线实例"),
               [row(NAMES[p],*(v["routes"].get(k,0) for k in ("hierarchy","depth_recovery","qwen_fallback","missing_3d")),
                    v["max_candidates"],v["totals"]["contracted"],v["totals"]["protected_rays"]) for p,v in audit.items()]),
        f"成功收缩 {audit_sum['contracted']} 次，共复核 {audit_sum['protected_rays']:,} 个指定射线实例，回退 {audit_sum['rollbacks']} 次。射线在拟合和排序中共享，统计限于参考框已使用的射线。",
        "",
        f"默认命令另从原始 RGB、LiDAR 和标定完成三平台各两条的真实 Qwen 重跑。封存 {verification['n']} 条输出后通过有向 IoU 评分烟测。该烟测检查入口和无核验器加载的运行路径。",
        "",
        "[正式登记](../../QWEN_TRAINING_FREE_METHOD.json) · [完整指标](results.json) · [协议](PROTOCOL.json) · [入口验收](ENTRY_VERIFICATION.json) · [复现命令](README.md)",
        ""
    ])


def main():
    result=load(RUN/"results.json")
    proof=load(RUN/"release-seal.json")
    assert proof["result"]==digest(RUN/"results.json") and proof["lock"]==digest(RUN/"lock.json")
    for p,h in proof["predictions"].items():
        assert h==digest(RUN/"predictions"/f"{p}.seal.json")
    verification=acceptance()
    (HERE/"REPORT_ZH.md").write_text(compose(result,verification),encoding="utf-8")
    (HERE/"ENTRY_VERIFICATION.json").write_text(json.dumps(verification,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for name in ("results.json","lock.json","release-seal.json"):
        copyfile(RUN/name,HERE/name)


if __name__=="__main__":
    main()
