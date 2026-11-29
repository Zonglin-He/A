"""Export source-only screening and, when sealed, the matched four-source study."""
from pathlib import Path

import numpy as np

from screen import ARMS, PLATFORMS, RUN, TABLE, digest, read, write

HERE = Path(__file__).resolve().parent
NAMES = dict(waymo="Vehicle", drone="Drone", quad="Quad", union="Union", pooled="全部查询")
MODES = dict(A="深度窗 + Qwen/90°", B="层次绑定 + Qwen/90°",
             C="深度窗 + Qwen/PCA", D="层次绑定 + Qwen/PCA")
KEYS = ("acc25","acc50","miou")


def table(columns, cells):
    return ["| "+" | ".join(columns)+" |", "| "+" | ".join(["---"]+["---:"]*(len(columns)-1))+" |",
            *["| "+" | ".join(r)+" |" for r in cells], ""]


def fmt(x, names=KEYS):
    return " / ".join(f"{x[k]:.2f}" for k in names)


def delta(values):
    return f"{values['delta']:+.2f} [{values['ci95'][0]:+.2f}, {values['ci95'][1]:+.2f}]"


def source_diagnostic():
    rows = [r for p in PLATFORMS for r in read(RUN/"screen"/f"{p}.metrics.json")]
    total = len(rows)
    groups = {}
    for arm in ("B","D"):
        levels = {"shared_physical": [], "hierarchy_only": [], "depth_only": [], "neither": []}
        comparator = "A" if arm == "B" else "C"
        for r in rows:
            a, b = (r["arms"][k] for k in (comparator,arm))
            routes = (a["route"]=="physical", b["route"]=="physical")
            name = {(True,True):"shared_physical",(False,True):"hierarchy_only",
                    (True,False):"depth_only",(False,False):"neither"}[routes]
            levels[name].append(100*(b["official"]-a["official"]))
        groups[arm] = {k:dict(n=len(v), mean_pp=float(np.mean(v)) if v else None,
                              pooled_contribution_pp=float(sum(v)/total)) for k,v in levels.items()}
    return groups


def source_tables(screen, diagnostics):
    macro, pooled = screen["macro"], screen["oracle"]["pooled"]
    overview = [[a,MODES[a],fmt(macro[a]["official"]),fmt(pooled[a]["official"]),
                 f"{pooled[a]['candidates_mean']:.2f}",str(pooled[a]['routes'].get("qwen_fallback",0)),
                 f"{pooled[a]['cpu_ms']['median']:.2f}"] for a in ARMS]
    rows=[]
    for p in PLATFORMS:
        for a,r in screen["oracle"][p].items():
            median = [f"{r['centers'][k]['median']:.3f}" for k in ("center_first","center_oracle","center_best")]
            rows.append([NAMES[p],a,fmt(r["official"]),fmt(r["oriented"],("acc50","miou")),
                         " / ".join(median),str(r["centers"]["center_first"]["n"]),
                         f"{r['candidates_mean']:.2f}",str(r["routes"].get("qwen_fallback",0)),
                         f"{r['cpu_ms']['median']:.2f}"])
    audit=[]
    for a,r in pooled.items():
        x=r["audit"]
        count=x.get("audit_rays",0)
        audit.append([a,f"{x.get('selection_rays_passed',0):,}",str(x.get("rollbacks",0)),
                      f"{x.get('audit_changes',0):,} / {count:,}",f"{(1-x.get('audit_changes',0)/count)*100:.2f}%"])
    return [
        "## 源域校准结果", "",
        "2,461 条查询分别来自 Vehicle 758、Drone 922、Quad 781。Acc@25、Acc@50、mIoU 都是候选 Oracle，单位为百分比。",
        "CPU 时延包含独立射线审计，8 个并发 worker 轮换运行顺序。缺失三维读出单列，不计入回退次数。", "",
        *table(["实验","物理支持与朝向","官方等权宏平均","官方查询合并","平均真实候选","Qwen 回退数","CPU 中位 ms"],overview),
        *table(["平台","实验","官方三指标","有向 Acc@50 / mIoU",
                "首框 / IoU Oracle / 最佳中心误差中位数（m）","中心样本数","平均候选","Qwen 回退","CPU 中位 ms"],rows),
        "中心按原始 LiDAR 坐标计算。首框是第一个走统一构框规则的候选。最佳中心是在候选池内以中心误差做离线 Oracle。"
        "无框的查询仍在 IoU 分母中，中心误差仅在存在预测框时计算。", "",
        *table(["源域等权配对变化（pp）","Acc@25","Acc@50","mIoU"],
               [[k,*(delta(v[m]) for m in KEYS)] for k,v in screen["pairs"]["macro"].items()]),
        "括号为按平台分层的录制级配对 bootstrap 95% 区间。源域校准的 Drone 和 Quad 各含一条录制，区间只反映已有录制上的不确定性。", "",
        *table(["实验","通过 Selection 检查的射线实例", "回滚候选", "Audit 首交变化 / 总数", "Audit 首交一致率"],audit),
        f"在 {screen['audit_toggle_cases']} 条校准查询上逐分支开关 Audit，候选列表逐框相同。"
        "不同实验关联到的 Audit 射线及候选数不同，表中审计百分比对应各自的射线实例。", "",
        "### 层次绑定的覆盖变化", "",
        *table(["对照","物理支持条件","查询数","条件平均 mIoU Δ（pp）","合并分数贡献（pp）"],[
            [a+" − "+("A" if a=="B" else "C"), name, str(v["n"]),
             "—" if v["mean_pp"] is None else f"{v['mean_pp']:+.2f}", f"{v['pooled_contribution_pp']:+.2f}"]
            for a,g in diagnostics.items() for name,v in g.items()]),
        "depth_only 表示深度窗形成有效区域而层次绑定回退。各组贡献加总为合并查询的 Oracle mIoU 变化。"
        "这是覆盖变化的配对描述。", "",
    ]


def cross_intervals(result):
    arms = tuple(result["paired"])
    boot = {arm: [] for arm in arms}
    for i,p in enumerate(PLATFORMS):
        pred = read(RUN/"predictions"/f"{p}.json")
        rows = read(RUN/"predictions"/f"{p}.scores.json")
        roster = {r["uid"]:r["recording"] for r in read(TABLE/"inputs"/f"{p}-val.json")}
        records, unit = np.unique([roster[r["uid"]] for r in pred], return_inverse=True)
        assert len(pred)==len(rows)
        selection = np.random.default_rng(20261130+i).integers(len(records),size=(10000,len(records)))
        mass = np.bincount(unit)[selection].sum(1)
        for arm in arms:
            for s in PLATFORMS:
                if s==p:
                    continue
                a,b=(np.array([r["s"]["official"][k][s] for r in rows]) for k in ("A",arm))
                shifts=((b>.25).astype(float)-(a>.25), (b>.50).astype(float)-(a>.50), b-a)
                boot[arm].append(100*np.stack([np.bincount(unit,weights=d)[selection].sum(1)/mass for d in shifts]))
    out = {}
    for arm,draws in boot.items():
        assert len(draws)==6
        out[arm] = {k:list(map(float,np.quantile(v,[.025,.975])))
                    for k,v in zip(KEYS,np.mean(draws,axis=0),strict=True)}
    return out


def val_tables(result, transfer_ci):
    if result is None:
        return ["## 四源匹配复测", "", "C 和 D 已按源域规则进入四源复测。正式 Val 结果以全平台预测封存后的评分为准。", ""]
    official=result["metrics"]["official"]
    oriented=result["metrics"]["oriented"]
    rows=[]
    for a,r in official.items():
        for s,x in r["settings"].items():
            rows.append([a,NAMES[s],*[fmt(x["per_platform"][p]) for p in PLATFORMS],fmt(x["pooled"]),fmt(x["macro"])])
    cross=[(s,t) for s in PLATFORMS for t in PLATFORMS if s!=t]
    ci=[]
    for a, note in result["paired"].items():
        lo,hi=note["union"]["miou_ci"]
        al,ah=note["union"]["acc50_ci"]
        ci.append([a,f"[{al:+.2f}, {ah:+.2f}]",f"[{lo:+.2f}, {hi:+.2f}]"])
    headline=[]
    for a,x in official.items():
        y=oriented[a]
        headline.append([a,fmt(x["settings"]["union"]["pooled"]),fmt(x["cross_macro"]),fmt(x["oracle"]["pooled"]),
                         fmt(y["settings"]["union"]["pooled"]),fmt(y["cross_macro"])])
    comparator = official["A"]
    control_pool = comparator["settings"]["union"]["pooled"]
    findings=[]
    for a, item in official.items():
        if a=="A":
            continue
        union=item["settings"]["union"]["pooled"]
        cross_delta={k:item["cross_macro"][k]-comparator["cross_macro"][k] for k in KEYS}
        transfer_text=" / ".join(f"{cross_delta[k]:+.2f} [{transfer_ci[a][k][0]:+.2f}, {transfer_ci[a][k][1]:+.2f}]" for k in KEYS)
        findings.append([a, " / ".join(f"{union[k]-control_pool[k]:+.2f}" for k in KEYS), transfer_text,
                         f"{item['oracle']['pooled']['miou']-union['miou']:.2f}"])
    return [
        "## 四源匹配复测", "",
        f"全量 {result['n']:,} 条查询。各格依次为 Acc@25 / Acc@50 / mIoU（%）。B 在源域未进入重训。",
        "Union 使用平台等额采样。纯跨域宏平均按六个非对角方向等权。", "",
        *table(["实验","官方 Union","官方跨域宏平均","官方候选 Oracle","有向 Union","有向跨域宏平均"],headline),
        *table(["实验","训练域","Vehicle Val","Drone Val","Quad Val","查询合并","平台等权"],rows),
        *table(["迁移方向",*official],[
            [f"{NAMES[s]} → {NAMES[t]}",*[fmt(a["settings"][s]["per_platform"][t]) for a in official.values()]] for s,t in cross]),
        *table(["Union 相对 A 的 95% 配对区间（pp）","Acc@50","mIoU"],ci),
        *table(["实验","Union 相对 A（pp）","六方向宏平均相对 A 及 95% 配对区间（pp）","Union mIoU 选择差距（pp）"],findings),
        f"A 的 Union mIoU 选择差距为 {comparator['oracle']['pooled']['miou']-control_pool['miou']:.2f} pp。"
        "该数为候选 Oracle mIoU 减最终 mIoU，受候选分布与选择器共同影响。", "",
        "每个配置依照同一源域录制划分、同一损失和 1,536 步训练预算独立拟合。A 的候选逐框核对后复用了正式权重与决策。"
        "Val 已有项目曝光。", "",
    ]


def export():
    screen_path=RUN/"selection.json"
    source=read(screen_path)
    diagnostics=source_diagnostic()
    full=RUN/"results.json"
    result=read(full) if full.exists() else None
    transfer_ci={}
    if result is not None:
        seal=read(RUN/"release-seal.json")
        assert seal["screen"]==digest(screen_path) and seal["results"]==digest(full)
        transfer_ci=cross_intervals(result)
    out=RUN/"export"
    out.mkdir(exist_ok=True)
    selected="、".join(source["arms_for_fit"]) or "无"
    lines=[
        "# Lean Shared Extent 物理输入 2×2 对照", "",
        "同一套 Qwen 读出、三轴观测等价区间与单层关系核验器。只替换支持区域和第二个朝向。"
        "每个区域尝试两个朝向、每个朝向最多三个尺寸，整池上限 18。原参考框、低证据回退和排序决策沿用锁定实现。", "",
        f"源域 Oracle 筛选保留 **{selected}**。B 与 D 共用 Fit-only 层次树。Selection 与 Audit 首交分别处理。"
        "树使用原中央 Fit 最少 5 回波的区域准入，所有区域随后走同一构框规则。", "",
        *source_tables(source,diagnostics), *val_tables(result,transfer_ci),
        "[冻结协议](PROTOCOL.json) · [复现命令](README.md) · [聚合数值](results.json)", "",
    ]
    (out/"REPORT_ZH.md").write_text("\n".join(lines),encoding="utf-8")
    write(out/"results.json",dict(screen=source, source_coverage_diagnostic=diagnostics,
                                  val=result, cross_transfer_pair_intervals=transfer_ci))
    write(out/"RECEIPT.json",dict(protocol=digest(HERE/"PROTOCOL.json"), screen=digest(screen_path),
         val=digest(full) if result is not None else None,
         files={f:digest(out/f) for f in ("REPORT_ZH.md","results.json")},
         code={f.name:digest(f) for f in sorted(HERE.glob("*.py"))}))
    print(out,flush=True)


if __name__=="__main__":
    export()
