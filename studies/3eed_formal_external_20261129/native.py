"""Run the released 3EED network and seal its forward outputs before label access."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from itertools import batched
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
WORK=REPO.parent
RUN=WORK/"runs/3eed-formal-external-20261129"
TABLE=WORK/"runs/3eed-table2-extent-20261129"
CORE=WORK/"runs/3eed-lean-core-ablation-20261129"
UPSTREAM=WORK/"assets/upstream-3eed"
RUNTIME=WORK/"assets/3eed-native-runtime"
DATA=WORK/"assets/data/3eed_dataset"
ZIP=WORK/"assets/archives/baseline_ckpt_pred.zip"
RELEASED=WORK/"assets/baseline-3eed/final_6384/ckpt_6384.pth"
RELEASE_SHA="bfdedb97971fb31640c5a78790716dc9547953caa646489138f048375e645ec8"
PLATFORMS=("waymo","drone","quad")
SOURCES=(*PLATFORMS,"union")
VIEWS=("F","FL","FR","SL","SR")
VAL_N=dict(waymo=3782,drone=2984,quad=2928)
NOUN=re.compile(r"\b(?:car|vehicle|sedan|van|truck|bus|pedestrian|person|man|woman|people|child|boy|girl|cyclist|biker|bicycle|bike|taxi|suv|jeep|trailer|walker|worker)\b",re.I)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def write(path,value):
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(path)


def configure():
    sys.path[:0]=[str(UPSTREAM),str(WORK/"assets/3eed-native-deps")]
    os.chdir(RUNTIME)
    torch.set_num_threads(2)


def blind(event,args):
    if event=="open" and isinstance(args[0],(str,bytes,Path)):
        name=Path(os.fsdecode(args[0]))
        if "labels-offline" in name.parts or name.name=="meta_info.json":
            raise PermissionError(f"Annotations unavailable during native inference: {name}")


def release_proof():
    assert digest(RELEASED)==RELEASE_SHA
    with ZipFile(ZIP) as z:
        ck=[n for n in z.namelist() if n.endswith((".pth",".pt",".safetensors")) and not n.startswith("__MACOSX")]
        cfg=json.loads(z.read("final_6384/config.json"))
    assert ck==["final_6384/ckpt_6384.pth"] and set(cfg["dataset"])==set(PLATFORMS)
    return dict(checkpoint=digest(RELEASED),archive=digest(ZIP),state_paths=ck,config=cfg,kind="Released Checkpoint",
                selection_protocol="Original released training/selection policy, not a recording-matched retraining")


def create_model():
    from models.bdetr import BeaUTyDETR

    return BeaUTyDETR(num_class=256,num_obj_class=485,input_feature_dim=3,num_queries=256,num_decoder_layers=6,
                      self_position_embedding="loc_learned",contrastive_align_loss=True,butd=False,self_attend=True)


def load_model(source):
    path=RELEASED if source=="released_union" else RUN/"training"/source/"best.pth"
    proof=release_proof() if source=="released_union" else read(path.with_name("complete.json"))
    assert digest(path)==proof["checkpoint"]
    # Namespace is the sole extra trusted format in the public release.
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    assert "model" in checkpoint
    net=create_model()
    net.load_state_dict({k.removeprefix("module."):v for k,v in checkpoint["model"].items()},strict=True)
    sizes=dict(total=sum(p.numel() for p in net.parameters()),trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
    if source=="released_union":
        parms=checkpoint.get("args",{})
        if isinstance(parms,argparse.Namespace):
            parms=vars(parms)
        if isinstance(parms,dict) and "dataset" in parms:
            assert set(parms["dataset"])==set(PLATFORMS)
        proof["epoch"]=checkpoint.get("epoch")
    return net.eval().requires_grad_(False).cuda(),sizes,proof


def inputs(row):
    from utils.transform_waymo import transform_to_front_view

    frame=row["frame"]
    filename=frame["points"]
    if "points" in row["missing"] or not Path(filename).is_file():
        return None,None
    pcd=np.load(filename,allow_pickle=False) if filename.endswith(".npy") else np.fromfile(filename,np.float32).reshape(-1,4)
    if not len(pcd):
        return None,None
    rng=np.random.default_rng(frame["seed"])
    xyz=pcd[rng.choice(len(pcd),16384,replace=len(pcd)<16384),:3].astype(np.float32)
    if not np.isfinite(xyz).all():
        return None,None
    platform=frame["target"]
    if platform=="waymo":
        xyz,_=transform_to_front_view(xyz,np.zeros((1,7)),VIEWS[frame["suffix"]])
    elif platform=="drone":
        xyz[:,2]+=1.8
    caption=" ".join(frame["text"].replace(","," ,").split())
    return xyz.astype(np.float32),caption


def forward(net,rows,workers):
    data=list(workers.map(inputs,rows))
    live=[i for i,(x,_) in enumerate(data) if x is not None]
    boxes=np.zeros((len(rows),256,6),np.float32)
    if not live:
        return boxes,np.zeros((len(rows),256,1),np.float32),[-1]*len(rows)
    captions=[data[j][1] for j in live]
    sentence=[s+" . not mentioned" for s in captions]
    pcd=torch.as_tensor(np.stack([data[i][0] for i in live]),device="cuda")
    out=net(dict(point_clouds=pcd,text=sentence))
    raw=torch.cat((out["last_center"],out["last_pred_size"]),-1)
    semantic=((out["last_proj_queries"]@out["proj_tokens"].transpose(-1,-2))/.07).softmax(-1)
    tokens=net.tokenizer(sentence,padding="longest",return_offsets_mapping=True,return_tensors="pt")["offset_mapping"].numpy()
    assert tokens.shape[1]==semantic.shape[-1]
    logits=np.zeros((len(rows),256,tokens.shape[1]),np.float32)
    boxes[live]=raw.cpu().numpy()
    logits[live]=semantic.cpu().numpy()
    top=[-1]*len(rows)
    for i,j in enumerate(live):
        n=NOUN.search(captions[i])
        ofs=tokens[i]
        mask=((ofs[:,1]>n.start())&(ofs[:,0]<n.end())) if n else ((ofs[:,1]>ofs[:,0])&(ofs[:,0]<len(captions[i])))
        if mask.any():
            order=np.argsort(-logits[j][:,mask].sum(-1),kind="stable")
            chosen=next((int(k) for k in order if np.isfinite(boxes[j,k]).all() and (boxes[j,k,3:]>0).all()),-1)
            top[j]=chosen
    return boxes,logits,top


def predict(source,batch,limit):
    configure()
    root=RUN/("smoke" if limit else "predictions")/source
    root.mkdir(parents=True,exist_ok=True)
    net,sizes,checkpoint=load_model(source)
    inventory=read(TABLE/"inventory.json")
    sys.addaudithook(blind)

    with torch.inference_mode(),ThreadPoolExecutor(10) as workers:
        for p in PLATFORMS:
            f=TABLE/"inputs"/f"{p}-val.json"
            assert digest(f)==inventory["inputs"][f"{p}-val"]
            rows=read(f)
            assert len(rows)==VAL_N[p]==len({r["uid"] for r in rows})
            if limit:
                rows=rows[:limit]
            folder=root/p
            folder.mkdir(exist_ok=True)
            lock=dict(input=digest(f),checkpoint=checkpoint["checkpoint"],native_code=digest(Path(__file__)),batch=batch,labels_read=False)
            warm=min(batch,len(rows))
            forward(net,rows[:warm],workers)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            docs=[]
            for i,chunk in enumerate(batched(rows,batch)):
                pred,soft,top=forward(net,chunk,workers)
                output=folder/f"{i:04d}.npz"
                got=folder/f"{i:04d}.json"
                with output.with_suffix(".tmp").open("wb") as stream:
                    np.savez(stream,boxes=pred,token_posteriors=soft)
                output.with_suffix(".tmp").replace(output)
                items=[dict(uid=r["uid"],top=j,box=pred[k,j].tolist() if j>=0 else None) for k,(r,j) in enumerate(zip(chunk,top,strict=True))]
                write(got,dict(output=digest(output),rows=items))
                docs.append(digest(got))
                if i%64==0:
                    print(source,p,min((i+1)*batch,len(rows)),len(rows),flush=True)
            torch.cuda.synchronize()
            write(root/f"{p}.seal.json",dict(lock,n=len(rows),shards=docs,seconds=perf_counter()-start,
                    gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_peak_reserved=torch.cuda.max_memory_reserved(),
                    counts=sizes,provenance=checkpoint))
            print("Native predictions sealed",source,p,len(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",choices=("released_union",*SOURCES))
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--smoke",type=int)
    opt=parser.parse_args()
    predict(opt.source,opt.batch,opt.smoke)
