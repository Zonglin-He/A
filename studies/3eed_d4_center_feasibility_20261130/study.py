"""Four fixed-support tests for constrained horizontal center recovery."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"3eed_d4_mechanism_diagnosis_20261130"))
from mechanism_inputs import CORE, ORACLE, REG, base, bbox_scene, complete, depth_regions
from mechanism_inputs import frozen_data, init_worker, one_iou, oracle_rows, truth
from run_templates import metrics, subsets
from center_projection import EPS, box_constraints, closest_point, contains_rectangle, put_center, visual_constraints

RUN = base.WORK/"runs/3eed-d4-center-feasibility-20261130"
ARMS = ("D4","C1","C2","oracle")


def reconstruct(scene, reference, support, rays):
    from unified import project

    return complete(project(reference,support,rays,scene.transform,dict(ray_casts=0)),scene,rays)


def build_query(job):
    from geometry import extent_corners
    from trace_pairs import box_axes

    item, reply, frozen = job
    base_box = frozen["boxes"]["D4"]
    out = dict(uid=item["uid"],suffix=frozen["suffix"],boxes=dict.fromkeys(ARMS[:3],base_box),
               stage="no_support")
    if base_box is None or reply is None or reply["2d"]["value"] is None:
        return out
    scene,span,roi_ids = bbox_scene(item,reply)
    if scene is None or scene.window is None or not len(roi_ids):
        return out
    selected = depth_regions(scene.evidence,scene.spec,scene.size,scene.window,span,1)
    if not selected:
        return out
    ids = selected[0].associated
    rays = scene.rays[ids]
    g = scene.evidence.g
    reference = np.asarray(frozen["boxes"]["reference_size"],dtype=float)
    axes = box_axes(reference[6])
    support = g.rigid_xyz(selected[0].points,scene.raw_from_model)
    local = (support-reference[:3]) @ axes
    vmin,vmax = local.min(axis=0),local.max(axis=0)
    half = reference[3:6]/2
    low,high = vmax[:2]-half[:2], vmin[:2]+half[:2]
    eye = (np.linalg.inv(scene.transform)[:3,3]-reference[:3]) @ axes
    mode = (eye[:2]<vmin[:2]).astype(int) - (eye[:2]>vmax[:2]).astype(int)
    implied = (vmin[:2]+vmax[:2])/2 + mode*(reference[3:5]-vmax[:2]+vmin[:2])/2
    assert np.allclose(implied,0,atol=EPS,rtol=0), item["uid"]
    output, replay = reconstruct(scene,reference,support,rays)
    assert np.allclose(output,base_box,atol=EPS,rtol=0), item["uid"]

    out.update(reference=reference.tolist(),support_count=len(ids),vmin=vmin.tolist(),vmax=vmax.tolist(),
               mode=mode.tolist(),low=low.tolist(),high=high.tolist(),
               z_support_enclosed=bool(vmin[2]>=-half[2]-EPS and vmax[2]<=half[2]+EPS),
               stage="point_empty",audits=dict(D4=dict(replay,n=len(rays))))
    if np.any(low-high>EPS):
        return out

    # Collapse an inverted interval narrower than the numerical comparison tolerance.
    mid = (low+high)/2
    hi = np.maximum(high,mid)
    lo = np.minimum(low,mid)
    out.update(low=lo.tolist(),high=hi.tolist(),stage="image_unsupported")
    assert np.all(lo<=EPS) and np.all(hi>=-EPS)
    ref_c1 = put_center(reference,axes,mid)
    c1,c1_audit = reconstruct(scene,ref_c1,support,rays)
    out["boxes"]["C1"] = c1.tolist()
    out["audits"]["C1"] = dict(c1_audit,n=len(rays))
    out["pre_C1"] = ref_c1[:3].tolist()

    k, _, dist, _ = scene.spec.validated()
    if np.any(dist) or not np.allclose(k[2],[0,0,1]):
        return out
    transform = scene.transform
    cam = g.rigid_xyz(extent_corners(reference[:3],reference[3:6],axes),transform)
    camera_basis = transform[:3,:3] @ axes[:,:2]
    image_a,image_b = visual_constraints(cam,camera_basis,k,scene.window)
    point_a,point_b = box_constraints(lo,hi)
    a,b = np.r_[point_a,image_a],np.r_[point_b,image_b]
    shift = closest_point(np.zeros(2),a,b)
    coverage = contains_rectangle(cam,k,scene.window)
    out.update(stage="joint_empty",constraints=[a.tolist(),b.tolist()],d4_coverage=coverage)
    if shift is None:
        return out

    pre = put_center(reference,axes,shift)
    corners = cam + shift @ camera_basis.T
    built_ok = contains_rectangle(corners,k,scene.window)
    assert built_ok is True, item["uid"]
    if np.linalg.norm(shift)<=EPS:
        out.update(stage="already_feasible",pre_C2=reference[:3].tolist())
        new = np.asarray(base_box)
    else:
        new,audit = reconstruct(scene,pre,support,rays)
        out["boxes"]["C2"] = new.tolist()
        out["audits"]["C2"] = dict(audit,n=len(rays))
        out.update(stage="moved",pre_C2=pre[:3].tolist(),shift=float(np.linalg.norm(shift)))
    final = g.rigid_xyz(extent_corners(new[:3],new[3:6],axes),transform)
    out["c2_complete_coverage"] = contains_rectangle(final,k,scene.window)
    return out


def score_query(job):
    from metrics import box_geometry
    from trace_pairs import box_axes

    p,item,reply,row,gt,history = job
    b = row["boxes"]
    b["oracle"] = b["D4"]
    diag = {}
    center, _, _, corners = box_geometry(gt[:7])
    has_reference = "reference" in row
    clear_support = False
    if has_reference:
        ref = np.asarray(row["reference"])
        axes = box_axes(ref[6])
        true_local = (center-ref[:3]) @ axes
        true_corners = (corners-ref[:3]) @ axes
        gmin,gmax = true_corners.min(0)[:2],true_corners.max(0)[:2]
        l,u = np.asarray(row["vmin"])[:2],np.asarray(row["vmax"])[:2]
        mode = np.asarray(row["mode"])
        boundary = np.where(mode>0,l-gmin,np.where(mode<0,u-gmax,(l+u-gmin-gmax)/2))
        scale = mode*(ref[3:5]-(gmax-gmin))/2
        assert np.allclose(boundary+scale,-true_local[:2],rtol=0,atol=EPS)
        diag["decomposition"] = np.c_[mode,boundary,scale,-true_local[:2]].tolist()
        clear_support = (history["selected_gt"] >= 5 and history["gt"] > 0
                         and history["selected_gt"] >= .8*history["selected"]
                         and history["selected_gt"] >= .8*history["gt"])
        if row["stage"] != "point_empty":
            low,high = (np.asarray(row[key]) for key in ("low","high"))
            off = true_local[:2]
            closest = np.clip(off,low,high)
            diag.update(cp_gt=bool(np.all(abs(off-closest)<=EPS)),
                        width=(high-low).tolist(),cp_residual=float(np.linalg.norm(off-closest)),
                        c0_error=float(np.linalg.norm(off)),oracle_shift=float(np.linalg.norm(closest)))
            if np.linalg.norm(closest)>EPS:
                scene,span,_ = bbox_scene(item,reply)
                region, = depth_regions(scene.evidence,scene.spec,scene.size,scene.window,span,1)
                assert len(region.associated)==row["support_count"]
                support = scene.evidence.g.rigid_xyz(region.points,scene.raw_from_model)
                fitted,audit = reconstruct(scene,put_center(ref,axes,closest),support,
                                           scene.rays[region.associated])
                b["oracle"] = fitted.tolist()
                row["audits"]["oracle"] = dict(audit,n=len(region.associated))
            if "constraints" in row:
                a,bound = (np.asarray(v) for v in row["constraints"])
                diag["joint_gt"] = bool(np.all(a @ off <= bound+EPS))
                joint = closest_point(off,a,bound)
                if joint is not None:
                    diag["joint_residual"] = float(np.linalg.norm(joint-off))
            diag["pre_error"] = dict(oracle=diag["cp_residual"],D4=diag["c0_error"],
                   C1=float(np.linalg.norm(np.asarray(row["pre_C1"])[:2]-center[:2])),
                   C2=float(np.linalg.norm(np.asarray(row.get("pre_C2",ref[:3]))[:2]-center[:2])))
    values = one_iou((p,row,gt))
    assert values["official"]["D4"]==history["official"]["D4"]
    assert values["oriented"]["D4"]==history["oriented"]["D4"]
    diag["xy"] = {name:None if value is None else float(np.linalg.norm(np.asarray(value)[:2]-center[:2]))
                  for name,value in b.items()}
    return dict(uid=row["uid"],stage=row["stage"],clear_support=clear_support,diag=diag,
                audits=row.get("audits",{}),z_support_enclosed=row.get("z_support_enclosed"),
                d4_coverage=row.get("d4_coverage"),final_coverage=row.get("c2_complete_coverage"),
                shift=row.get("shift",0.),**values)


def take(items,fn=np.mean):
    values = list(items)
    return float(fn(values)) if values else None


def decompose(rows):
    x = np.array([part for r in rows for part in r["diag"].get("decomposition",[])],dtype=float)
    if not len(x):
        return {}
    out = {}
    for key,group in (("low_face",x[x[:,0]>0]),("high_face",x[x[:,0]<0]),("midpoint",x[x[:,0]==0]),
                      ("all",x)):
        if not len(group):
            continue
        _,bound,size,total = group.T
        stronger = abs(total) < np.maximum(abs(bound),abs(size))-EPS
        out[key] = dict(n=len(group),mae=[take(abs(t)) for t in (bound,size,total)],
                        signed_median=[take(t,np.median) for t in (bound,size,total)],
                        opposite_sign=int(np.sum(bound*size<0)),cancel_reduces_larger=int(stronger.sum()))
    return out


def summary(rows):
    from collections import Counter

    cp = [r for r in rows if "cp_gt" in r["diag"]]
    joint = [r for r in cp if "joint_residual" in r["diag"]]
    moved = [r for r in cp if r["stage"]=="moved"]
    audited = [v for r in rows for v in r["audits"].values()]
    axes = np.asarray([r["diag"]["width"] for r in cp],dtype=float)
    common = [r for r in rows if r["diag"]["xy"]["D4"] is not None]
    z_rows = [r for r in rows if r["z_support_enclosed"] is not None]
    return dict(n=len(rows),stage=dict(Counter(r["stage"] for r in rows)),
        physical=dict(n=len(cp),gt_inside=sum(r["diag"]["cp_gt"] for r in cp),
                      anchored_z_covers=sum(r["z_support_enclosed"] for r in z_rows),has_reference=len(z_rows),
                      width_median=np.median(axes,axis=0).tolist() if len(axes) else None,
                      oracle_median_shift=take((r["diag"]["oracle_shift"] for r in cp),np.median),
                      improves_ref=sum(r["diag"]["c0_error"]-r["diag"]["cp_residual"]>EPS for r in cp)),
        visual=dict(n=len(joint),gt_inside=sum(r["diag"]["joint_gt"] for r in joint),
                    d4_covers=sum(r["d4_coverage"] is True for r in cp),
                    joint_evaluable=sum(r["d4_coverage"] is not None for r in cp),
                    coverage_after_completion=sum(r["final_coverage"] is True for r in joint),
                    coverage_after_completion_moved=sum(r["final_coverage"] is True for r in moved),
                    move_median=take((r["shift"] for r in moved),np.median),
                    best_ref_error_joint=take(r["diag"]["joint_residual"] for r in joint),
                    best_ref_error_physical_same=take(r["diag"]["cp_residual"] for r in joint),
                    improved_ref=sum(r["diag"]["pre_error"]["C2"]+EPS<r["diag"]["pre_error"]["D4"] for r in moved),
                    worsened_ref=sum(r["diag"]["pre_error"]["C2"]>r["diag"]["pre_error"]["D4"]+EPS for r in moved)),
        xy_median={name:take((r["diag"]["xy"][name] for r in common),np.median) for name in ARMS},
        xy_mae={name:take(r["diag"]["xy"][name] for r in common) for name in ARMS},
        xy_pre_median={name:take((r["diag"]["pre_error"][name] for r in cp),np.median) for name in ARMS},
        xy_post_feasible_median={name:take((r["diag"]["xy"][name] for r in cp),np.median) for name in ARMS},
        moved_miou={name:take(100*r["official"][name] for r in moved) for name in ARMS},
        boundary=decompose(rows),boundary_clear_support=decompose(r for r in rows if r["clear_support"]),
        rays=sum(v["n"] for v in audited),rollback=sum(v["rollback"] for v in audited),
        max_accepted_delta=max((v["max_depth_change"] for v in audited),default=0.))


def run(mode,workers):
    if mode=="build":
        sys.addaudithook(base.blind)
    roster,inventory,cache,baseline = frozen_data()
    inputs = dict(code={f:base.digest(HERE/f) for f in ("study.py","center_projection.py")},
                  registration=base.digest(REG),baseline=base.digest(CORE/"core-seal.json"),
                  geometry={f:base.digest(HERE.parent/f) for f in (
                      "3eed_d4_physical_evidence_20261130/physical_entry.py",
                      "3eed_unified_hypotheses_20261129/unified.py")},
                  arms=list(ARMS),oracle="closest GT horizontal center within point domain only",
                  image="cover original Qwen 2D ROI with projected fixed reference envelope before completion")
    stamp = RUN/"predictions.seal.json"
    with ProcessPoolExecutor(workers,initializer=init_worker) as pool:
        if mode=="build":
            payload = {}
            for p,group in roster.items():
                jobs = ((r,cache[r["uid"]],baseline[p][r["uid"]]) for r in group)
                estimates = list(pool.map(build_query,jobs,chunksize=16))
                assert [r["uid"] for r in estimates]==[r["uid"] for r in group]
                path = RUN/f"{p}.predictions.json"
                base.write(path,estimates)
                payload[p] = base.digest(path)
                print(p,len(estimates),"sealed",flush=True)
            base.write(stamp,dict(protocol=inputs,payloads=payload,labels_read=False))
            return
        signature = base.read(stamp)
        assert signature["protocol"]==inputs and not signature["labels_read"]
        paths = {p:RUN/f"{p}.predictions.json" for p in roster}
        assert all(signature["payloads"][p]==base.digest(v) for p,v in paths.items())
        out = {}
        for p,group in roster.items():
            previous,_ = oracle_rows(ORACLE,f"{p}.diagnosis.json")
            target = truth(inventory,p)
            data = base.read(paths[p])
            jobs = ((p,r,cache[r["uid"]],box,target[r["uid"]],previous[r["uid"]])
                    for r,box in zip(group,data,strict=True))
            out[p] = list(pool.map(score_query,jobs,chunksize=16))
            base.write(RUN/f"{p}.scored.json",out[p])
            print(p,len(out[p]),"scored",flush=True)
    result = dict(seal=base.digest(stamp),protocol=inputs,
                  scores=metrics(out,roster,ARMS,(("C2","C1"),)),
                  strata={p:summary(r) for p,r in subsets(out).items()})
    base.write(HERE/"results.json",result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("build","score"))
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    run(args.mode,args.workers)
