"""Make aggregate figures and private examples from the scored panels."""
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from verifier_trials import RUN, PLATFORMS, base, read, write

NAMES=("Vehicle","Drone","Quadruped")
PALETTE=("#355dc4","#007f71","#ca6148")


def summary_figure(output):
    rows=[read(RUN/f"measures-{p}-private.json") for p in PLATFORMS]
    fig,axs=plt.subplots(ncols=3,figsize=(12.4,3.5),layout="constrained")
    for platform,color,rr in zip(NAMES,PALETTE,rows,strict=True):
        stats=[r["metrics"]["official"] for r in rr]
        valid=[s["rays"]["equivalent"]["spearman"] for s in stats if s["rays"].get("equivalent") and s["rays"]["equivalent"]["spearman"] is not None]
        vals=[max(i["gap"] for i in s["ambiguity"]) for s in stats if s["ambiguity"]]
        axs[0].hist(valid,bins=np.linspace(-1,1,17),weights=np.ones(len(valid))/len(valid),histtype="step",linewidth=1.8,color=color,label=platform)
        axs[1].hist(vals,bins=np.linspace(0,1,21),weights=np.ones(len(vals))/len(vals),histtype="step",linewidth=1.8,color=color)
    stats=[r["metrics"]["official"] for rr in rows for r in rr]
    for name,label,color in (("full","Equivalent",PALETTE[0]),("scale","Scale perturbation",PALETTE[2])):
        vals=np.sort([q["trials"][name]["regret"] for q in stats])
        axs[2].plot(vals,np.arange(1,len(vals)+1)/len(vals),label=label,color=color,lw=1.8)
    titles=("Ray loss vs. IoU","Within-reference ambiguity","Candidate selection regret")
    labels=("Within-query Spearman correlation","Largest IoU gap per query","Oracle IoU minus selected IoU")
    for ax,title,label in zip(axs,titles,labels,strict=True):
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold")
        ax.set_xlabel(label)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.20)
    axs[0].set_ylabel("Share of eligible queries")
    axs[0].legend(frameon=False,fontsize=8)
    axs[2].legend(frameon=False,fontsize=8,loc="lower right")
    fig.savefig(output/"observation_ambiguity.png",dpi=175)
    fig.savefig(output/"observation_ambiguity.pdf")
    plt.close(fig)


def draw(ax,box,mat,edges,color):
    from metrics import box_geometry

    if box is None:
        return
    vertices=box_geometry(box)[3]
    if mat is not None:
        rot,move,K=mat
        cam=vertices@rot.T+move
        uv=cam@K.T
        use=(cam[:,2]>1.e-5)
        points=uv[:,:2]/np.where(use,uv[:,2],1.)[:,None]
    else:
        use=np.ones(len(vertices),bool)
        points=vertices[:,:2]
    for a,b in edges:
        if use[a] and use[b]:
            ax.plot(points[[a,b],0],points[[a,b],1],color=color,alpha=.9,lw=1.2)


def qualitative(output):
    from metrics import EDGES
    from geometry import camera

    figure,axs=plt.subplots(nrows=6,ncols=2,figsize=(12,17),layout="constrained")
    legend=[]
    for j,p in enumerate(PLATFORMS):
        manifest={r["uid"]:r for r in read(base.TABLE/"inputs"/f"{p}-val.json")}
        truth={r["uid"]:r["box"] for r in read(base.TABLE/"labels-offline"/f"{p}-val.json")}
        ext={r["uid"]:r for r in read(RUN/f"external-match-{p}-private.json")}
        pred={r["uid"]:r for r in read(base.RUN/"predictions"/f"{p}.json")}
        candidates=[r for r in read(RUN/f"measures-{p}-private.json") if r["uid"] in ext and r["route"]=="physical"]
        success=sorted((r for r in candidates if r["metrics"]["official"]["trials"]["full"]["selected"]>.65),key=lambda r:r["uid"])
        miss=sorted((r for r in candidates if r["metrics"]["official"]["trials"]["full"]["selected"]<.30 and r["metrics"]["official"]["trials"]["full"]["oracle"]>.60),key=lambda r:r["uid"])
        for i,r in enumerate((success[0],miss[0])):
            uid=r["uid"]
            frame=manifest[uid]["frame"]
            target=truth[uid]
            old=ext[uid]["native_box"]+[0.]
            if p=="drone":
                old[2]-=1.8
            if p=="waymo":
                angle=(0,-45,45,-90,90)[frame["suffix"]]
                old[:3]=Rotation.from_euler("z",-angle,degrees=True).apply(old[:3]).tolist()
                old[6]=-np.deg2rad(angle)
            b=pred[uid]
            own=b["pool"]["equivalent"][b["selected"]["equivalent_attention"]["union"]]
            sp,_,tr=camera(frame)
            kk=sp.validated()[0]
            ax,bev=axs[j*2+i]
            with Image.open(frame["rgb"]) as img:
                w,h=img.size
                ax.imshow(img.convert("RGB"))
            raw=np.load(frame["points"],allow_pickle=False) if frame["points"].endswith(".npy") else np.fromfile(frame["points"],"<f4").reshape(-1,4)
            delta=raw[:,:2]-target[:2]
            visible=np.isfinite(delta).all(1)&(np.abs(delta)<10.).all(1)
            all_iou=r["metrics"]["official"]["trials"]["full"]
            bev.scatter(raw[visible,0],raw[visible,1],s=.4,c="#444444",alpha=.35,rasterized=True)
            for x,c in ((target,"#20ba7a"),(old,"#ff8e43"),(own,"#386eff")):
                draw(ax,x,(tr[:3,:3],tr[:3,3],kk),EDGES,c)
                draw(bev,x,None,EDGES,c)
            ax.set(xlim=(0,w),ylim=(h,0))
            ax.set_title(fill(frame["text"],width=71),fontsize=8,loc="left")
            ax.axis("off")
            bev.set(xlim=(target[0]-9,target[0]+9),ylim=(target[1]-9,target[1]+9),aspect="equal")
            bev.set_title(f"{NAMES[j]} · {'success' if i==0 else 'ranking error'}\nLean {all_iou['selected']:.2f} · 3EED {ext[uid]['iou']:.2f} · Oracle {all_iou['oracle']:.2f}",fontsize=9)
            legend.append(dict(platform=p,uid=uid,case="success" if i==0 else "ranking",ours=all_iou["selected"],released=ext[uid]["iou"],oracle=all_iou["oracle"]))
    figure.suptitle("Examples · ground truth (green) · published 3EED (orange) · Lean (blue)",fontsize=12)
    figure.savefig(output/"qualitative-private.png",dpi=150)
    plt.close(figure)
    write(output/"qualitative-private.json",legend)


def equivalent_examples(output):
    from geometry import camera
    from metrics import EDGES, ious, init_evaluator

    evaluator=init_evaluator()
    fig,axs=plt.subplots(nrows=3,ncols=2,figsize=(13,11),layout="constrained")
    cards=[]
    for j,p in enumerate(PLATFORMS):
        inputs=read(base.TABLE/"inputs"/f"{p}-val.json")
        gt={r["uid"]:r["box"] for r in read(base.TABLE/"labels-offline"/f"{p}-val.json")}
        pred=read(base.RUN/"predictions"/f"{p}.json")
        rank=read(RUN/"p0"/f"{p}.json")
        evidence=read(RUN/"evidence"/f"{p}.json")
        best=None
        for fa, pr, re, ev in zip(inputs,pred,rank,evidence,strict=True):
            uid=fa["uid"]
            assert uid==pr["uid"]==re["uid"]==ev["uid"]
            if not ev["ray"].get("equivalent") or ev["ray"]["equivalent"][0] is None:
                continue
            options=pr["pool"]["equivalent"]
            winner=pr["selected"]["equivalent_attention"]["union"]
            for f in ev["families"]:
                if len(f["family"])!=3 or not f["audit"] or any(v[1]+v[2] for v in f["audit"]):
                    continue
                if any(f["role"].get(n) is None for n in ("reference","prior","minimum")):
                    continue
                boxes={name:f["family"][i] for name,i in f["role"].items()}
                if any(box not in options for box in boxes.values()) or options[winner] not in boxes.values():
                    continue
                y=ious(gt[uid],boxes,p,pr["suffix"],evaluator)["official"]
                gap=max(y.values())-min(y.values())
                if best is None or gap>best[0]:
                    vals={n:dict(iou=y[n],ray=ev["ray"]["equivalent"][options.index(b)],
                                 logit=re["scores"]["full"][options.index(b)], selected=options[winner]==b) for n,b in boxes.items()}
                    best=gap,uid,fa["frame"],boxes,vals
        if best is None:
            continue
        gap,uid,frame,boxes,vals=best
        charts=axs[j]
        sp,_,tr=camera(frame)
        with Image.open(frame["rgb"]) as img:
            w,h=img.size
            charts[0].imshow(img.convert("RGB"))
        charts[0].set(xlim=(0,w),ylim=(h,0))
        charts[0].set_title(NAMES[j]+" · "+fill(frame["text"],83),loc="left",fontsize=8)
        charts[0].axis("off")
        base_camera=(tr[:3,:3],tr[:3,3],sp.validated()[0])
        gtbox=gt[uid]
        colors={"reference":"#804ab1","minimum":"#e68a3f","prior":"#2f5ee8"}
        details=[]
        for ax,transform in zip(charts,(base_camera,None),strict=True):
            draw(ax,gtbox,transform,EDGES,"#20ba7a")
            for name,b in boxes.items():
                draw(ax,b,transform,EDGES,colors[name])
        for name,v in vals.items():
            star=" · selected" if v["selected"] else ""
            details.append(f"{name}: IoU {v['iou']:.3f}, ray loss {v['ray']:.3f} m, score {v['logit']:.2f}{star}")
        charts[1].set(xlim=(gtbox[0]-8,gtbox[0]+8),ylim=(gtbox[1]-8,gtbox[1]+8),aspect="equal")
        charts[1].set_title("\n".join(details),fontsize=8)
        cards.append(dict(platform=p,uid=uid,iou_gap=gap,values=vals))
    fig.suptitle("Same-reference hypotheses · independent first hits held fixed",fontsize=12)
    fig.savefig(output/"hypotheses-private.png",dpi=150)
    plt.close(fig)
    write(output/"hypotheses-private.json",cards)


if __name__=="__main__":
    output=RUN/"figures"
    output.mkdir(exist_ok=True)
    summary_figure(output)
    base.configure_features(False)
    qualitative(output)
    equivalent_examples(output)
