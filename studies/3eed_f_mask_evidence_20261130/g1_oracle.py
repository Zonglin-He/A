"""Offline, annotation-aware support attribution. Never imported by regular inference."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from mask_geometry import HERE,OUT,PATCH_OUT,PLATFORMS,TABLE,MaskEvidence,digest,fixed,patch_study,read,write
from patch_geometry import grid_for,visual_manifest
from evidence_run import group_summary,paired
import fallback_study as previous

GRIDS={}
EVALUATOR=None


def setup(grids):
    global GRIDS,EVALUATOR
    patch_study.init(False,grids)
    GRIDS=grids
    previous.harness.init_worker()
    EVALUATOR=previous.harness.EVALUATOR


def calculate(job):
    from metrics import box_geometry,ious

    p,row,reply,gt,anchor=job
    c,d,r,_=box_geometry(gt[:7])
    def inside(xyz):return (abs((xyz-c)@r)<=d+1e-8).all(1)
    f=row['frame']
    grid=grid_for(f['rgb_sha'],GRIDS[f['rgb_sha']])
    geometry=MaskEvidence(f,grid,'G1',oracle_membership=inside)
    boxes,case,route,_,_=geometry.hypothesis(reply)
    if route!='physical':
        return dict(uid=row['uid'],applied=False,returns=geometry.associated,boxes=anchor,values=None),None
    tensors=patch_study.common.encode(boxes,case)
    features=np.concatenate((tensors[0],grid.descriptors(case,boxes)),axis=-1)
    scores=ious(gt,dict(enumerate(boxes)),p,f['suffix'],EVALUATOR)
    center=[float(np.linalg.norm(np.asarray(x[:3])-c)) for x in boxes]
    return dict(uid=row['uid'],applied=True,returns=geometry.associated,boxes=boxes,values=scores,centers=center),(features,*tensors[1:])


def main():
    OUT.mkdir(exist_ok=True)
    roster,panel=fixed()
    r=read(PATCH_OUT/'release-seal.json')
    assert r['result']==digest(PATCH_OUT/'results.json') and r['lock']==digest(PATCH_OUT/'lock.json')
    seal=read(PATCH_OUT/'models/F6/seal.json')
    weight=PATCH_OUT/'models/F6/model.safetensors'
    assert seal['checkpoint']==digest(weight)
    assert read(PATCH_OUT/'results.json')['model_receipts']['F6']==digest(weight.with_name('seal.json'))
    # Verify the three label-blind reference files before beginning any oracle operation.
    for p in PLATFORMS:
        file=PATCH_OUT/'predictions'/f'{p}.json'
        stamp=file.with_suffix('.seal.json')
        assert digest(stamp)==r['predictions'][p] and not read(stamp)['labels_read'] and read(stamp)['payload']==digest(file)
    from qwen_cache import get_replies,input_key

    patch_study.common.configure_features(False)
    model=patch_study.extension()().eval()
    model.load_state_dict(load_file(weight))
    cache,_=get_replies(tuple(p+'-val' for p in PLATFORMS))
    inventory=read(TABLE/'inventory.json')
    all_rows={}; grids=visual_manifest()
    with ProcessPoolExecutor(8,initializer=setup,initargs=(grids,)) as ex:
        for p,split in roster.items():
            file=TABLE/'labels-offline'/f'{p}-val.json'
            assert digest(file)==inventory['labels'][p+'-val']
            labels={r['uid']:r['box'] for r in read(file)}
            archive=read(PATCH_OUT/'predictions'/f'{p}.json')
            scored=read(PATCH_OUT/'predictions'/f'{p}.scores.json')
            jobs=[]
            for row,a,s in zip(split['val'],archive,scored,strict=True):
                assert row['uid']==a['uid']==s['uid']
                jobs.append((p,row,cache[input_key(row['frame'])],labels[row['uid']],a['arms']['F5']['boxes']))
            result=list(ex.map(calculate,jobs,chunksize=8))
            applied=[t for r,t in result if r['applied']]
            if applied:
                x,e,m=(torch.as_tensor(np.stack(kind)) for kind in zip(*applied,strict=True))
                with torch.inference_mode():indices=iter(model(x,e,m).masked_fill(~m,-torch.inf).argmax(1).tolist())
            private=[]
            for (case,_),old,a in zip(result,scored,archive,strict=True):
                chosen=next(indices) if case['applied'] else a['selected']['F6']['matched']
                metrics={}
                for mode in ('official','oriented'):
                    base=old[mode]['F6']
                    g1=case['values'][mode] if case['applied'] else None
                    if g1 is None:new=base['oracle']; final=base['matched']
                    else:
                        new=max(g1.values()); final=g1[chosen]
                    metrics[mode]=dict(g0=base['oracle'],g1=new,combined=max(new,base['oracle']),g0_selected=base['matched'],g1_selected=final)
                center=np.asarray(labels[case['uid']][:3])
                original=min((float(np.linalg.norm(np.asarray(b[:3])-center)) for b in a['arms']['F5']['boxes'] if b is not None),default=None)
                best=min(case['centers']) if case['applied'] else original
                private.append(dict(uid=case['uid'],used=case['applied'],returns=case['returns'],boxes=case['boxes'],chosen=chosen,
                                    g0_candidates=len(a['arms']['F5']['boxes']),g1_candidates=len(case['boxes']),
                                    g0_best_center=original,g1_best_center=best,**metrics))
            write(OUT/f'oracle-{p}-private.json',private)
            all_rows[p]=private
            print('Offline oracle',p,sum(x['used'] for x in private),len(private),flush=True)
    names=('g0','g1','combined','g0_selected','g1_selected')
    pairs={}
    groups={p:[r['recording'] for r in roster[p]['val']] for p in PLATFORMS}
    sheet={}
    for metric in ('official','oriented'):
        stats={name:{p:np.asarray([r[metric][name] for r in rows]) for p,rows in all_rows.items()} for name in names}
        # Reuse paired recording bootstrap with the same fixed cluster draws.
        import evidence_run
        evidence_run.NEW=('G1',)
        pairs[metric]=paired({'A':stats['g0'],'G1':stats['g1']},groups)['G1']
        sheet[metric]={k:group_summary(v) for k,v in stats.items()}
    by_p={}
    for p,rows in all_rows.items():
        used=[r for r in rows if r['used']]
        centers=[r for r in used if r['g0_best_center'] is not None]
        by_p[p]=dict(n=len(rows),used=len(used),support_median=float(np.median([r['returns'] for r in used])) if used else None,
                     conditional_oracle={key:float(np.mean([r['official'][key] for r in used])*100) for key in names[:3]} if used else {},
                     paired_center_n=len(centers),center_median={g:float(np.median([r[g+'_best_center'] for r in centers])) for g in ('g0','g1')} if centers else {},
                     private_sha=digest(OUT/f'oracle-{p}-private.json'))
    counts={k:float(np.mean([r[k+'_candidates'] for rows in all_rows.values() for r in rows])) for k in ('g0','g1')}
    result=dict(mode='offline GT-membership only',model=digest(weight),roster=panel,n=sum(map(len,all_rows.values())),average_candidates=counts,
                metrics=sheet,paired_g1_minus_g0_ci95=pairs,platforms=by_p,protocol=digest(HERE/'PROTOCOL.json'))
    write(OUT/'g1-results.json',result)
    print(result['metrics']['official']['g1']['pooled'],flush=True)


if __name__=='__main__':main()
