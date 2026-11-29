"""Export pretraining geometry and the fixed matched-reference comparison."""
from preflight import HERE,PLATFORMS,RUN,SETTINGS,digest,lock,prev,read,write

LABELS=dict(waymo="Vehicle",drone="Drone",quad="Quadruped",union="Union")
METRICS=("acc25","acc50","miou")
KINDS=("original","enclosing")


def triple(x):
    return " / ".join(f"{x[k]:.2f}" for k in METRICS)


def source_mechanics(pilot,config):
    lines=["| 训练设置对应的几何 | 校准平台 | Oracle Acc@50 原 → 包络 | Oracle mIoU 原 → 包络 | 支持覆盖率 原 → 包络 | 体积比 P50 / P90 / P99 | 独立 Audit 一致率 原 → 包络 |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    def pct(v,name):
        if name=="coverage":
            return 100*v["covered"]/v["points"]
        a=v["checks"]
        return 100*(1-a["audit_changes"]/a["audit_rays"])
    for s in SETTINGS:
        key=config[s]
        use=PLATFORMS if s=="union" else (s,)
        for p in use:
            item=pilot[p]["by_key"][key]
            a,b=(item["evaluation"][name] for name in KINDS)
            x,y=(item["diagnostics"][name] for name in KINDS)
            ratio=item["diagnostics"]["paired"]
            oracle=" | ".join(f"{a[k]:.2f} → {b[k]:.2f}" for k in ("acc50","miou"))
            lines.append(f"| {LABELS[s]} | {LABELS[p]} | {oracle} | "
                         f"{pct(x,'coverage'):.2f} → {pct(y,'coverage'):.2f} | "
                         f"{ratio['median']:.2f} / {ratio['p90']:.2f} / {ratio['p99']:.2f} | "
                         f"{pct(x,'audit'):.3f} → {pct(y,'audit'):.3f} |")
    return lines


def validation(metrics):
    lines=["| 训练设置 | 参考框 | Vehicle | Drone | Quadruped | 合并 |",
           "| --- | --- | ---: | ---: | ---: | ---: |"]
    for s in SETTINGS:
        for name,label in (("original","Qwen 尺寸"),("enclosing","物理支持包络")):
            d=metrics[s][name]
            cells=[d["per_platform"][p] for p in PLATFORMS]+[d["pooled"]]
            lines.append(f"| {LABELS[s]} | {label} | "+" | ".join(map(triple,cells))+" |")
    return lines


def paired(metrics):
    rows=["| 训练设置 | Oracle Acc@50 原 → 包络 | Oracle mIoU 原 → 包络 | ΔAcc@50［95% 区间］ | ΔmIoU［95% 区间］ | 救回 / 丢失 |",
          "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for s in SETTINGS:
        d=metrics[s]
        o,q=(d[k]["pooled"] for k in ("original_oracle","enclosing_oracle"))
        b,a=(d[k]["pooled"] for k in KINDS)
        change=[f"{a[k]-b[k]:+.2f} [{d[k+'_ci'][0]:+.2f}, {d[k+'_ci'][1]:+.2f}]" for k in ("acc50","miou")]
        rows.append(f"| {LABELS[s]} | {o['acc50']:.2f} → {q['acc50']:.2f} | "
                    f"{o['miou']:.2f} → {q['miou']:.2f} | {' | '.join(change)} | {d['rescued']} / {d['lost']} |")
    return rows


def main():
    pins=lock()
    source=read(RUN/"pretrain.json")
    result=read(RUN/"results.json")
    fit=result["fit_lock"]
    assert fit["source_preflight"]==digest(RUN/"pretrain.json") and fit["geometry"]==pins["choice"]
    assert fit["temperature"]==pins["temperature"] and result["labels_after_freeze"]
    official=result["metrics"]["official"]
    oriented=result["metrics"]["oriented"]
    key=fit["geometry"]["union"]
    union_source=[source["per_platform"][p]["by_key"][key] for p in PLATFORMS]
    points,covered=(sum(v["diagnostics"]["original"][k] for v in union_source) for k in ("points","covered"))
    source_oracle={arm:{k:sum(v["evaluation"][arm][k] for v in union_source)/len(PLATFORMS)
                       for k in ("acc50","miou")} for arm in KINDS}
    checks=[result["audit"][p][key] for p in PLATFORMS]
    total=sum(r["audit_rays"] for r in checks)
    changed=sum(r["audit_changes"] for r in checks)
    verify=sum(r["selection_checks"] for r in checks)
    rollback=sum(r["rollbacks"] for r in checks)
    union=official["union"]
    official_delta={k:union["enclosing"]["pooled"][k]-union["original"]["pooled"][k] for k in METRICS}
    oracle_delta=union["enclosing_oracle"]["pooled"]["miou"]-union["original_oracle"]["pooled"]["miou"]
    oriented_delta=oriented["union"]["enclosing"]["pooled"]["miou"]-oriented["union"]["original"]["pooled"]["miou"]
    lines=[
        "# Support-enclosing Reference · 匹配实验", "",
        "对照为上一轮已封存的 Lean Shared Extent。0.8 倍深度窗、最少 5 点、按源域锁定的离地阈值和温度 0.025 沿用同一配置。"
        "仅把每个区域–姿态的参考框扩展到覆盖物理支持。竖直方向沿用原参考框的底面。两个版本使用同样的候选上限 18、"
        "观测等价投影、特征、单层 Attention 和训练目标。",
        "", "## 训练前检查", "",
        "2,461 条录制分离的官方 Train 校准查询。先生成无标签候选并封存，再用同一标注计算 Oracle。"
        "体积比在对应区域、姿态的两组参考框间配对。覆盖率按支持点实例数加权，同一支持在两个姿态中重复计数。Audit 对每个版本自身参考框计算一致率。",
        "", *source_mechanics(source["per_platform"],fit["geometry"]), "",
        f"Union 校准的支持覆盖率为 {100*covered/points:.2f}% → 100.00%。候选 Oracle 为 "
        f"{source_oracle['original']['acc50']:.2f}% → {source_oracle['enclosing']['acc50']:.2f}% Acc@50，"
        f"{source_oracle['original']['miou']:.2f}% → {source_oracle['enclosing']['miou']:.2f}% mIoU。Oracle 对平台等权。",
        "",
        "所有新参考框的完整支持均在数值容差内。100 个含不同 yaw、坡度与相机相对位置的合成几何检查验证了固定原底面和无扩展时逐值相等。",
        "", "## 匹配训练与官方 Val", "",
        "包络版在 Vehicle-only、Drone-only、Quadruped-only 和均衡 Union 上各训练一次，沿用基线的 1,536 步、96 视图每步。"
        "复用已封存的基线预测。包络版预测封存后，在同一批 Val 查询上按官方标注重评两者，共 9,694 条。"
        "Vehicle、Drone 和 Quadruped 的分母分别为 3,782、2,984 和 2,928。每格为 Acc@25 / Acc@50 / mIoU（%）。",
        "", *validation(official), "",
        "差值以百分点报告。区间来自按平台分层、录制成组的配对重采样。",
        "", *paired(official), "",
        f"Union 包络候选执行 {verify:,} 次 Selection 复核，有 {rollback:,} 次回退。"
        f"独立 Audit 的首交一致率为 {100*(1-changed/total):.3f}%（{total-changed:,}/{total:,} 个参考–候选–射线实例）。"
        "该结论针对同一参考框的候选收缩和相应射线。不同参考框可以产生不同首交深度。",
        "", "## 有向 IoU 补充", "", *validation(oriented), "", *paired(oriented), "",
        "## 结论", "",
        f"保留 Lean Shared Extent 原参考框。Union 的官方 Acc@50 为 {official_delta['acc50']:+.2f} pp，"
        f"mIoU 为 {official_delta['miou']:+.2f} pp，候选 Oracle mIoU 为 {oracle_delta:+.2f} pp。"
        f"有向 mIoU 的变化为 {oriented_delta:+.2f} pp，配对区间包含零。Quadruped-only 的官方合并指标提高，Drone-only 下降。",
        "把窗口内全部支持纳入参考框提高了覆盖率，也使部分参考框显著增大。实验没有逐点实例标签，无法确定有多少退化直接来自被纳入的背景点。"
        "论文中的原方法应明确说明 Qwen 直立尺寸是参考上限，后续投影只能收缩。",
        "",
        "公开 Val 有既往项目曝光，Drone 与 Quadruped 的独立录制数量少。窗口支持点可能含有背景，因此包络覆盖率不能衡量点级实例纯度。",
        "", "## 复现", "", "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "study=studies/3eed_support_enclosing_20261129",
        "../.venv/bin/python -u $study/preflight.py build",
        "../.venv/bin/python -u $study/preflight.py score",
        "for phase in train-banks train val-banks predict; do",
        "    ../.venv/bin/python -u $study/matched.py \"$phase\"",
        "done",
        "../.venv/bin/python -u $study/score_enclosing.py",
        "../.venv/bin/python -u $study/export.py",
        "```", "",
        "[数学说明](METHOD_NOTE.md) · [固定实验协议](PROTOCOL.json) · [训练前结果](pretrain.json) · "
        "[Val 聚合结果](results.json) · [匹配基线](../3eed_lean_params_20261129/REPORT_ZH.md)",
    ]
    (RUN/"REPORT_ZH.md").write_text("\n".join(lines)+"\n")
    write(RUN/"release-seal.json",dict(pins=pins,fit=fit,checkpoints=result["checkpoints"],predictions=result["prediction_seals"],
          code={f.name:digest(f) for f in sorted([*HERE.glob("*.py"),HERE/"METHOD_NOTE.md",HERE/"PROTOCOL.json"])},
          outputs={f:digest(RUN/f) for f in ("pretrain.json","results.json","REPORT_ZH.md")}))
    print("Study report and release seal exported",flush=True)


if __name__=="__main__":
    main()
