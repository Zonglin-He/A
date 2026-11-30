"""Teacher-force the native Qwen box response on original image and text."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image
import torch

from native_cohort import HERE, RUN, base, read_panel

BATCH = 24


def response(box):
    coords = ",".join(str(v) for v in box)
    return '[{"bbox_2d":[' + coords + '],"label":"object"}]'


@lru_cache(maxsize=32)
def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def answer_tokens(tokenizer, box):
    answer = response(box)
    start = answer.index("[",1)+1
    stop = answer.index("]",start)
    encoded = tokenizer(answer,add_special_tokens=False,return_offsets_mapping=True)
    numeric = [any(c.isdigit() for c in answer[max(a,start):min(b,stop)])
               if a < stop and b > start else False for a,b in encoded.offset_mapping]
    ids = encoded.input_ids
    assert any(numeric) and sum(numeric)<len(ids)
    assert tokenizer.decode(ids,clean_up_tokenization_spaces=False) == answer
    return ids,numeric


def pack_jobs(processor, jobs, prefix):
    prompts = [
        processor.apply_chat_template(
            [dict(role="user", content=[dict(type="image"), dict(type="text", text=prefix+text)])],
            tokenize=False, add_generation_prompt=True,
        )
        for _,text,_ in jobs
    ]
    inputs = processor(text=prompts,images=[rgb(file) for file,_,_ in jobs],
                       padding=True,return_tensors="pt")
    payload = []
    tokenizer = processor.tokenizer
    for source,mask,(_,_,box) in zip(inputs.input_ids,inputs.attention_mask,jobs,strict=True):
        tokens,numeric = answer_tokens(tokenizer,box)
        prompt = source[mask.bool()].tolist()
        payload.append((prompt,tokens,numeric))
    length = max(len(prefix_ids)+len(target) for prefix_ids,target,_ in payload)
    width = max(len(target) for _,target,_ in payload)
    ids = torch.full((len(jobs),length),tokenizer.pad_token_id,dtype=torch.long)
    mask = torch.zeros_like(ids)
    target_ids = torch.zeros((len(jobs),width),dtype=torch.long)
    answer_mask = torch.zeros_like(target_ids,dtype=torch.bool)
    numeric_mask = torch.zeros_like(answer_mask)
    for i,(prompt,target,numeric) in enumerate(payload):
        total=len(prompt)+len(target)
        ids[i,-total:]=torch.tensor(prompt+target)
        mask[i,-total:]=1
        target_ids[i,-len(target):]=torch.tensor(target)
        answer_mask[i,-len(target):]=True
        numeric_mask[i,-len(target):]=torch.tensor(numeric)
    indices=torch.arange(length-width-1,length-1)
    return dict(input_ids=ids,attention_mask=mask,pixel_values=inputs.pixel_values,
                image_grid_thw=inputs.image_grid_thw,logits_to_keep=indices), target_ids,answer_mask,numeric_mask


def batch_likelihood(processor,model,jobs,prefix, *, parity=False):
    inputs,targets,mask,numeric=pack_jobs(processor,jobs,prefix)
    inputs={k:v.to("cuda") for k,v in inputs.items()}
    values=model(**inputs,use_cache=False).logits.float()
    logp=values.log_softmax(dim=-1).gather(-1,targets.to("cuda")[...,None]).squeeze(-1).cpu()
    error=None
    if parity:
        complete = model(**{k:v for k,v in inputs.items() if k!="logits_to_keep"}, use_cache=False).logits
        ground = complete.index_select(1,inputs["logits_to_keep"]).float()
        direct = ground.log_softmax(dim=-1).gather(-1,targets.to("cuda")[...,None]).squeeze(-1).cpu()
        error=float(abs(logp[mask]-direct[mask]).max())
        assert error <= .02,error
    results=[]
    for i in range(len(jobs)):
        state=logp[i]
        relevant=state[mask[i]]
        assert torch.isfinite(relevant).all()
        results.append(dict(all=float(relevant.mean()),coords=float(state[numeric[i]].mean()),
                            tokens=int(mask[i].sum()),coordinate_tokens=int(numeric[i].sum())))
    return results,error


def score_batch(processor,model,jobs,prefix,stats, *, smoke=False):
    try:
        scores,error=batch_likelihood(processor,model,jobs,prefix,parity=smoke)
    except torch.cuda.OutOfMemoryError:
        if len(jobs)<=1 or smoke:
            raise
        stats["oom_splits"]+=1
    else:
        stats["forward_batches"]+=1
        stats["scored_rows"]+=len(jobs)
        if smoke:
            print("Full vs tail logit parity",error,flush=True)
        return scores
    torch.cuda.empty_cache()
    k=len(jobs)//2
    return (score_batch(processor,model,jobs[:k],prefix,stats)
            +score_batch(processor,model,jobs[k:],prefix,stats))


def derive_jobs(block):
    tasks={}
    sources=[]
    for arm,records in block.items():
        for row in records:
            info={}
            kinds=("choices",) if arm=="main" else ("d4","roi")
            for kind in kinds:
                choices=row[kind]
                trans=[]
                for text in row["texts"]:
                    table=[]
                    for box in choices:
                        key=(row["rgb"],text,tuple(box)) if box is not None else None
                        if key is not None:
                            if key not in tasks:
                                tasks[key]=(len(tasks),(row["image_path"],text,box))
                            table.append(tasks[key][0])
                        else:
                            table.append(None)
                    trans.append(table)
                info[kind]=trans
            sources.append((arm,info))
    return [job for _,job in tasks.values()],sources


@torch.inference_mode()
def run(smoke):
    sys.addaudithook(base.blind)
    _,blocks=read_panel()
    base.tf.configure()
    from common import MODEL, REVISION
    from run_full_qwen import PROMPTS, load_model

    processor,model,_=load_model(MODEL)
    timings=Counter()
    seals={}
    start=perf_counter()
    for p,block in blocks.items():
        jobs,sources=derive_jobs(block)
        if smoke:
            score_batch(processor,model,jobs[:2],PROMPTS["2d"],timings,smoke=True)
            return
        all_scores=[]
        for offset in range(0,len(jobs),BATCH):
            all_scores.extend(score_batch(processor,model,jobs[offset:offset+BATCH],PROMPTS["2d"],timings))
            if offset%240==0 or offset+BATCH>=len(jobs):
                print(p,len(all_scores),len(jobs),round(perf_counter()-start,1),flush=True)
        out={a:[] for a in block}
        for a,info in sources:
            out[a].append({k:[[None if index is None else all_scores[index] for index in row]
                              for row in matrix] for k,matrix in info.items()})
        path=RUN/f"{p}.likelihood.json"
        base.write(path,out)
        seals[p]=base.digest(path)
    base.write(RUN/"likelihood.seal.json",dict(candidates=base.digest(RUN/"candidates.seal.json"),labels_read=False,
                 model_revision=REVISION,payloads=seals,execution=dict(timings,seconds=perf_counter()-start,
                 training_steps=0,new_generations=0)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    run(parser.parse_args().smoke)
