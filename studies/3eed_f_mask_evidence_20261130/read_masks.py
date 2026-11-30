"""Run the official frozen WeVisOne decoder with no label inputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[2]
PATCH=WORK/'runs/3eed-f-patch-evidence-20261130'
OUT=WORK/'runs/3eed-f-mask-evidence-20261130'
REVISION='fcf8c8ca7fa481b514005ef591c8b72bed39618a'
SOURCE_REVISION='80ecbdddb9526727c312f2c837d97e0ddf04e01f'
ASSETS=WORK/'assets/models/WeVisOne-VL-2B'/REVISION
PACKAGE=WORK/'assets/external-baselines/wevisone-vl'
SHA={
    'model.safetensors':'5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e',
    'mask_decoder.pt':'5d42d641f5c493e1d3f48869d36f9d74ac2ba2fbd5146db8de513f19084a469f',
}
GROUND='the visible outdoor ground surface, including the road, pavement, sidewalk or bare soil, excluding vehicles, roofs, people and walls'
BATCH=8


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(path.read_bytes())


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n');tmp.replace(path)


def guard(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,Path)):
        from os import fsdecode
        p=Path(fsdecode(args[0]))
        if 'labels-offline' in p.parts or p.name=='meta_info.json':
            raise PermissionError('The mask reader accepts only RGB and expressions')


def plan():
    assert digest(PATCH/'panel.json')==read(PATCH/'panel-seal.json')['roster']
    roster=read(PATCH/'panel.json')
    target={}; ground={}
    for phases in roster.values():
        for rows in phases.values():
            for r in rows:
                f=r['frame']; image=f['rgb_sha']; key=r['uid']
                target[key]=(image,f['rgb'],f['text'])
                ground.setdefault(image,(image,f['rgb'],GROUND))
    return {'target':target,'ground':ground}


def run(limit):
    from importlib.metadata import version

    sys.addaudithook(guard)
    tasks=plan()
    assert subprocess.check_output(['git','-C',str(PACKAGE),'rev-parse','HEAD'],text=True).strip()==SOURCE_REVISION
    assert all(digest(ASSETS/n)==sha for n,sha in SHA.items())
    sys.path.insert(0,str(PACKAGE))
    from wevisone_vl.engine import WeVisOneVL
    from wevisone_vl.prompts import build_prompt

    folder=OUT/('mask-smoke' if limit else 'masks');folder.mkdir(exist_ok=True)
    pins=dict(official_revision=REVISION,code_revision=SOURCE_REVISION,source=digest(Path(__file__)),weights=SHA,
        configs={n:digest(ASSETS/n) for n in ('config.json','processor_config.json','chat_template.jinja','tokenizer.json')},
        panel=digest(PATCH/'panel-seal.json'),torch=torch.__version__,transformers=version('transformers'),
        protocol=digest(HERE/'PROTOCOL.json'),batch=BATCH,threshold=.5,token_budget={'target':48,'ground':96})
    model=None
    stamps={}; summary={}
    for role,assets in tasks.items():
        entries=list(assets.items())
        if limit:entries=entries[:limit]
        metrics=Counter(); wall=0.; boxes=Counter()
        for start in range(0,len(entries),BATCH):
            group=entries[start:start+BATCH]
            stamp=folder/f'{role}-{start:05d}.json'
            if not stamp.exists():
                if model is None:
                    model=WeVisOneVL(str(ASSETS),backend='transformers',device='cuda:0',dtype='bfloat16')
                    model.model.requires_grad_(False)
                    model.mask_decoder.requires_grad_(False)
                photos=[]
                t0=perf_counter()
                for uid,(sha,name,text) in group:
                    assert digest(Path(name))==sha
                    with Image.open(name) as im:photos.append(im.convert('RGB'))
                prompts=[build_prompt('segmentation',v[2]) for uid,v in group]
                out=model.predict_batch(photos,prompt=prompts,max_new_tokens=pins['token_budget'][role])
                torch.cuda.synchronize()
                elapsed=perf_counter()-t0
                result={}
                for (uid,(sha,_,_)),image,pred in zip(group,photos,out,strict=True):
                    applied=[]
                    for alpha in pred.masks:
                        assert alpha.shape==(image.height,image.width) and np.isfinite(alpha).all()
                        applied.append(alpha>=.5)
                    mask=None if not applied else applicable(role,applied)
                    status='ok' if mask is not None and mask.any() else 'no_mask' if mask is None else 'empty'
                    record=dict(status=status,masks=len(applied),boxes=len(pred.boxes),text_has_object='<OBJ>' in pred.response,
                                image=sha,area=float(mask.mean()) if mask is not None else 0.)
                    if status=='ok':
                        maskfile=folder/f'{role}-{uid}.npz'
                        temp=maskfile.with_suffix('.tmp')
                        with temp.open('wb') as f:np.savez_compressed(f,bits=np.packbits(mask),shape=np.array(mask.shape))
                        temp.replace(maskfile)
                        record.update(file=maskfile.name,sha=digest(maskfile))
                    result[uid]=record
                write(stamp,dict(pins=pins,records=result,seconds=elapsed))
            report=read(stamp)
            assert report['pins']==pins and list(report['records'])==[k for k,_ in group]
            for r in report['records'].values():
                if r['status']=='ok':assert digest(folder/r['file'])==r['sha']
                metrics[r['status']]+=1; boxes[str(r['masks'])]+=1
            wall+=report['seconds'];stamps[stamp.name]=digest(stamp)
            if start%(BATCH*10)==0 or start+BATCH>=len(entries):
                print(role,min(start+BATCH,len(entries)),len(entries),dict(metrics),round(wall,1),flush=True)
        summary[role]=dict(n=len(entries),statuses=metrics,mask_counts=boxes,duration_s=wall)
    write(folder/'seal.json',dict(pins=pins,stamps=stamps,summary=summary,labels_read=False))


def applicable(role,values):
    return values[0] if role=='target' else np.logical_or.reduce(values)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',type=int,default=0)
    run(cli.parse_args().smoke)
