"""Cross the sealed support sets with anchor and searched reference centers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from mechanism_inputs import HERE, PREVIOUS, REG, RUN, base, bbox_scene, complete, depth_regions
from mechanism_inputs import frozen_data, init_worker, one_iou, truth, unpack, verified_previous

CELLS = ("depth_anchor","space_anchor","depth_search","space_search")
TOL = 1e-8


def anchored_center(scene, ids, fixed):
    from cray_simple import pose_box

    g = scene.evidence.g
    frame = scene.evidence.frame
    points = g.rigid_xyz(scene.rays[ids],scene.evidence.raw["transform"])
    yaw = fixed[6]
    if frame["target"] == "waymo":
        yaw += np.deg2rad(g.WAYMO_ANGLES[frame["suffix"]])
    native = pose_box(points,None,fixed[3:6],yaw,scene.eye)
    return g.sensor_frame_box(native,frame["target"],frame["suffix"])[:3]


def build_query(job):
    from unified import project

    item, reply, d4, archived, other = job
    uid = item["uid"]
    reference = d4["boxes"]["reference_size"]
    assert archived["boxes"]["D4"] == d4["boxes"]["D4"]
    if reference is None or not archived["supports"] or other not in archived["details"]:
        return None
    scene, span, roi = bbox_scene(item,reply)
    assert len(roi) == archived["roi"]
    mask_depth = unpack(archived["supports"]["D4"],len(roi))
    mask_space = unpack(archived["supports"][other],len(roi))
    if min(mask_depth.sum(),mask_space.sum()) < 5:
        return None
    d4_support, = depth_regions(scene.evidence,scene.spec,scene.size,scene.window,span,1)
    assert np.array_equal(np.sort(d4_support.associated), roi[mask_depth])
    fixed = np.asarray(reference,dtype=float)
    searched = np.asarray(archived["details"][other]["reference"],dtype=float)
    assert np.array_equal(fixed[3:6],searched[3:6])
    raw = scene.evidence.g.rigid_xyz(scene.rays[roi],np.linalg.inv(scene.transform))
    d4_anchor = anchored_center(scene,roi[mask_depth],fixed)
    assert np.allclose(d4_anchor,fixed[:3],atol=TOL,rtol=0), uid
    space_anchor = anchored_center(scene,roi[mask_space],fixed)

    results, refs, audits = {}, {}, {}
    for name, mask, c in zip(CELLS,(mask_depth,mask_space,mask_depth,mask_space),
                            (fixed[:3],space_anchor,searched[:3],searched[:3]),strict=True):
        ref = np.r_[c,fixed[3:]]
        rays = scene.rays[roi[mask]]
        proof = project(ref,raw[mask],rays,scene.transform,dict(ray_casts=0))
        box, audit = complete(proof,scene,rays)
        results[name] = box.tolist()
        refs[name] = ref.tolist()
        audits[name] = dict(audit,n=len(rays))
    assert np.allclose(results["depth_anchor"],d4["boxes"]["D4"],atol=TOL,rtol=0),uid
    return dict(uid=uid,suffix=d4["suffix"],boxes=results,references=refs,audits=audits,
                masks=(archived["supports"]["D4"],archived["supports"][other]),roi=len(roi),
                archived_final=archived["boxes"][other],
                fixed_differs_from_archived_yaw=bool(abs(np.sin(fixed[6]-searched[6]))>TOL))


def measure_query(job):
    from metrics import box_geometry

    p,item,reply,row,gt = job
    scene, _, roi = bbox_scene(item,reply)
    assert len(roi)==row["roi"]
    xyz = scene.evidence.g.rigid_xyz(scene.rays[roi],np.linalg.inv(scene.transform))
    center, half, axes, _ = box_geometry(gt[:7])
    contained = (abs((xyz-center)@axes) <= half+TOL).all(1)
    support = []
    for code in row["masks"]:
        m = unpack(code,len(roi))
        support.append(dict(n=int(m.sum()), hit=int((m & contained).sum())))
    errors = {}
    for a in CELLS:
        final = np.asarray(row["boxes"][a][:3])-center
        ref = np.asarray(row["references"][a][:3])-center
        errors[a] = dict(xy=float(np.linalg.norm(final[:2])),z=float(abs(final[2])),
                         xyz=float(np.linalg.norm(final)),ref_xy=float(np.linalg.norm(ref[:2])),
                         ref_z=float(abs(ref[2])))
    return dict(uid=row["uid"], recording=item["recording"], target=int(contained.sum()),support=support,
                errors=errors, audited=row["audits"], yaw_diff=row["fixed_differs_from_archived_yaw"],
                **one_iou((p,row,gt)))


def contrasts(rows):
    arms = np.asarray([[r["errors"][a]["xy"] for a in CELLS] for r in rows])
    b,a,c,d = arms.T
    values = np.stack((a-b,d-c,c-b,d-a,d-c-a+b),axis=1)
    return values


def bootstrap(by_platform):
    numerators, denominators, actual = [], [], []
    for i,r in enumerate(by_platform.values()):
        if not r:
            continue
        diff = contrasts(r)
        _, group = np.unique([x["recording"] for x in r],return_inverse=True)
        n = group.max()+1
        index = np.random.default_rng(20261130+i).integers(n,size=(10000,n))
        numerators.append(np.stack([np.bincount(group,weights=v)[index].sum(1) for v in diff.T],axis=1))
        denominators.append(np.bincount(group)[index].sum(1))
        actual.extend(diff.tolist())
    q = np.quantile(sum(numerators)/sum(denominators)[:,None],[.025,.975],axis=0).T
    names = ("support_given_anchor","support_given_search","center_given_depth","center_given_space","interaction")
    return {k:dict(mean_m=float(v),ci95_m=ci.tolist())
            for k,v,ci in zip(names,np.mean(actual,axis=0),q,strict=True)}


def summary(rows):
    med = lambda seq: float(np.median(list(seq)))
    selected = [r for r in rows if r["target"]>0]
    arms = {}
    for a in CELLS:
        audit = [r["audited"][a] for r in rows]
        arms[a] = dict(errors={key:med(r["errors"][a][key] for r in rows)
                               for key in ("xy","z","xyz","ref_xy","ref_z")},
                       official_miou=100*float(np.mean([r["official"][a] for r in rows])),
                       ray_instances=sum(r["n"] for r in audit),
                       contracted=sum(r["contracted"] for r in audit),
                       rollbacks=sum(r["rollback"] for r in audit),
                       max_depth_change=max(r["max_depth_change"] for r in audit))
    sets = {}
    for i,a in enumerate(("depth","space")):
        sets[a] = dict(purity=float(np.mean([r["support"][i]["hit"]/r["support"][i]["n"] for r in rows])),
                       recall=float(np.mean([r["support"][i]["hit"]/r["target"] for r in selected])),
                       mean_n=float(np.mean([r["support"][i]["n"] for r in rows])),
                       zero_target=sum(r["support"][i]["hit"]==0 for r in selected))
    return dict(n=len(rows),roi_has_target=len(selected),support=sets,arms=arms,
                archived_yaw_changed=sum(r["yaw_diff"] for r in rows))


def run(phase,workers):
    if phase=="build":
        sys.addaudithook(base.blind)
    roster, inventory, cache, baseline = frozen_data()
    source, _ = verified_previous()
    RUN.mkdir(exist_ok=True)
    inputs = dict(code=base.digest(Path(__file__)), bindings=base.digest(HERE/"mechanism_inputs.py"),
                  parent=base.digest(PREVIOUS/"predictions.seal.json"),registration=base.digest(REG),
                  cells=CELLS, match_tolerance=TOL,
                  definition="cross frozen support membership with recomputed D4 center anchor or cached 3D reference center and fixed D4 dimensions/yaw")
    inputs["cells"] = list(CELLS)
    sealfile = RUN/"crossed.seal.json"
    with ProcessPoolExecutor(workers,initializer=init_worker) as pool:
        if phase=="build":
            payloads = {}
            for p, archive in source.items():
                lookup = {r["uid"]:r for r in roster[p]}
                for method in ("space_single","space_competitive"):
                    jobs = ((lookup[r["uid"]],cache[r["uid"]],baseline[p][r["uid"]],r,method)
                            for r in archive)
                    rows = [r for r in pool.map(build_query,jobs,chunksize=6) if r is not None]
                    path = RUN/f"{p}.{method}.crossed.json"
                    base.write(path,rows)
                    payloads[path.name] = base.digest(path)
                    print(p,method,len(rows),"crossed",flush=True)
            base.write(sealfile,dict(inputs=inputs,payloads=payloads,labels_read=False))
            return
        seal = base.read(sealfile)
        assert seal["inputs"]==inputs and not seal["labels_read"]
        assert all(base.digest(RUN/f)==h for f,h in seal["payloads"].items())
        out = {}
        for method in ("space_single","space_competitive"):
            records = {}
            for p in roster:
                lookup = {r["uid"]:r for r in roster[p]}
                gt = truth(inventory,p)
                selected = base.read(RUN/f"{p}.{method}.crossed.json")
                jobs = ((p,lookup[r["uid"]],cache[r["uid"]],r,gt[r["uid"]]) for r in selected)
                records[p] = list(pool.map(measure_query,jobs,chunksize=8))
                print(p,method,len(selected),"scored",flush=True)
            out[method] = dict(platform={p:summary(v) for p,v in records.items()},
                               pooled=summary([r for group in records.values() for r in group]),
                               xy_mean_effects=bootstrap(records))
    base.write(HERE/"crossed_results.json",dict(seal=base.digest(sealfile),results=out))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("build","score"))
    ap.add_argument("--workers",type=int,default=6)
    args = ap.parse_args()
    run(args.phase,args.workers)
