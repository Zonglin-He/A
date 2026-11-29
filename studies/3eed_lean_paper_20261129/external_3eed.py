"""Re-evaluate the original 3EED release on exact recording/frame/text matches."""
from collections import defaultdict
import json
import re
from zipfile import ZipFile

import numpy as np
import torch

from verifier_trials import base, RUN, PLATFORMS, digest, read, write


def tokens(text):
    return tuple(re.findall(r"\w+",text.lower().removesuffix("not mentioned").strip()))


def released(p,z):
    result={}
    for path in z.namelist():
        if path.startswith(f"final_6384/predictions/{p}/") and path.endswith("/prediction.json"):
            answer=json.loads(z.read(path))
            key=(answer["id"],tokens(answer["utterance"]))
            assert key not in result
            result[key]=answer
    return result


def run():
    import run as harness
    from metrics import ious, official_inputs
    from score_table import summary

    base.configure_features(False)
    harness.init_worker()
    evaluate=harness.EVALUATOR
    archive=base.TABLE.parent.parent/"assets/archives/baseline_ckpt_pred.zip"
    import common
    archive=common.WORK/"assets/archives/baseline_ckpt_pred.zip"
    results, pairs, recordings={},{},{}
    documents={}
    for p in PLATFORMS:
        inputs=base.TABLE/"inputs"/f"{p}-val.json"
        candidates=base.RUN/"predictions"/f"{p}.json"
        cfg=read(base.RUN/"release-seal.json")
        saved=candidates.with_suffix(".seal.json")
        assert cfg["predictions"][p]==digest(saved) and cfg["lock"]["inputs"][f"{p}-val"]==digest(inputs)
        assert read(saved)["payload"]==digest(candidates)
        documents[p]=(read(inputs),read(candidates))
    with ZipFile(archive) as z:
        for p,(rows,ours) in documents.items():
            lab=base.TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(lab)==read(base.TABLE/"inventory.json")["labels"][f"{p}-val"]
            gt={r["uid"]:r["box"] for r in read(lab)}
            records=released(p,z)
            old,new,native,g,archive_iou=[],[],[],[],[]
            kept=[]
            for r,pred in zip(rows,ours,strict=True):
                assert r["uid"]==pred["uid"]
                physical="/".join((p,r["recording"],r["frame_dir"]))
                ext=records.get((physical,tokens(r["frame"]["text"])))
                if ext is None:
                    continue
                target=gt[r["uid"]]
                label,_=official_inputs(target,np.zeros((1,8,3)),p,pred["suffix"])
                score=float(evaluate(label,torch.tensor([ext["pred_box"]],dtype=torch.float32))[0][0,0])
                b=pred["pool"]["equivalent"][pred["selected"]["equivalent_attention"]["union"]]
                old.append(score)
                archive_iou.append(ext["ious"][0])
                new.append(ious(target,{"new":b},p,pred["suffix"],evaluate)["official"]["new"])
                g.append(r["recording"])
                kept.append(dict(uid=r["uid"], native_box=ext["pred_box"],iou=score))
            a,b=np.asarray(old),np.asarray(new)
            assert len(a)==len(records)
            results[p]=dict(n=len(a),total=len(rows),paper_archive=summary(np.array(archive_iou)),
                            original_3eed=summary(a),ours=summary(b), max_delta_from_release=float(np.max(abs(a-archive_iou))))
            pairs[p]=(a,b)
            recordings[p]=g
            write(RUN/f"external-match-{p}-private.json",kept)
    results["pooled"]={"original_3eed":summary(np.concatenate([p[0] for p in pairs.values()])),
                       "ours":summary(np.concatenate([p[1] for p in pairs.values()]))}
    write(RUN/"external_3eed.json",dict(matches=results,paired=base.driver.interval(pairs,recordings),archive=digest(archive),
                                      protocol="exact frame+normalized utterance; native aligned 3EED boxes; current single-target official evaluator"))


if __name__=="__main__":
    run()
