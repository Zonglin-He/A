"""Read original Talk2Car Val RGB and produce fresh, blind frozen-Qwen replies."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile

import requests
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE.parent/"3eed_d4_c3_lite_20261130"), str(REPO/"tools/3eed_recovery")]
from c3_lite import base
from kitti_archives import RemoteZipFile, byte_range, save_member

RUN = base.WORK/"runs/3eed-qwen-cross-dataset-size-bias-20261130"
DATA = base.WORK/"assets/archives/nuscenes/val_commands.json"
ARCHIVE = ("https://drive.usercontent.google.com/download"
           "?id=1bhcdej7IFj5GqfvXGrHGPk2Knxe77pek&export=download&confirm=t")
COMMANDS_SHA = "56e2dc27ec1fd83e5e6fb910c6582a7331c591babd194257c8d9680ad22a3f9d"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
PER_SCENE = 3


def stable(value):
    return sha256(("qwen-size-bias-20261130|"+str(value)).encode()).hexdigest()


class PublicZip(RemoteZipFile):
    def __init__(self):
        self.url = ARCHIVE
        with requests.get(self.url+"&part=0-0",headers={"Range":"bytes=0-0"}, timeout=25,stream=True) as response:
            response.raise_for_status()
            assert response.status_code==206
            self.size = int(response.headers["Content-Range"].split("/")[-1])
        self.offset = 0

    def read(self,count=-1):
        end = self.size if count<0 else min(self.size,self.offset+count)
        if end<=self.offset:
            return b""
        start = self.offset
        out = byte_range(self.url+f"&part={start}-{end-1}",start,end-1)
        self.offset = end
        return out


def prepare():
    assert base.digest(DATA)==COMMANDS_SHA
    commands = base.read(DATA)
    by_scene = defaultdict(list)
    for row in commands["commands"]:
        if row["box_token"]:
            by_scene[row["scene_token"]].append(row)
    assert set(by_scene)==set(commands["scene_tokens"])
    keep = []
    for scene, rows in sorted(by_scene.items()):
        seen = set()
        for row in sorted(rows,key=lambda x:stable(x["command_token"])):
            camera = row["sample_token"]
            if camera in seen:
                continue
            keep.append(row)
            seen.add(camera)
            if len(seen)>=PER_SCENE:
                break
    with PublicZip() as stream, ZipFile(stream) as archive:
        members = {Path(i.filename).name:i for i in archive.infolist() if not i.is_dir()}
    image_dir = RUN/"talk2car"/"images"
    image_dir.mkdir(parents=True,exist_ok=True)

    def extract(row):
        name = row["t2c_img"]
        info = members[name]
        path = image_dir/name
        save_member(ARCHIVE+f"&member={info.header_offset}", info, path)
        with Image.open(path) as img:
            assert img.format=="JPEG"
            size = img.size
            img.verify()
        return dict(uid=stable(row["command_token"])[:24],rgb=str(path),
                    rgb_sha=base.digest(path),size=list(size),text=row["command"]), dict(
                    uid=stable(row["command_token"])[:24],command=row["command_token"],
                    recording=row["scene_token"],camera=row["sample_token"])
    with ThreadPoolExecutor(14) as pool:
        pairs = list(pool.map(extract,keep))
    frames, joins = zip(*pairs,strict=True)
    out = RUN/"talk2car"
    base.write(out/"inputs.json",frames)
    base.write(out/"joins.json",joins)
    base.write(out/"input-seal.json",dict(
        code=base.digest(Path(__file__)),commands=COMMANDS_SHA,archive=ARCHIVE,
        queries=len(frames),source_queries=len(commands["commands"]),scenes=len(by_scene),
        size_counts=dict(Counter(str(r["size"]) for r in frames)),
        rule="At most 3 distinct camera samples per scene, hash ordered using command tokens",
        inputs=base.digest(out/"inputs.json"),joins=base.digest(out/"joins.json")))
    print("Talk2Car Val RGB prepared",len(frames),"queries",len(by_scene),"scenes",flush=True)


def infer():
    import os
    import torch

    def guard(event,args):
        if event=="open" and isinstance(args[0],(str,bytes,Path)):
            path = Path(os.fsdecode(args[0]))
            if path.name in ("val_commands.json","joins.json"):
                raise PermissionError("Talk2Car labels and joins are closed during Qwen inference.")

    sys.addaudithook(guard)
    base.tf.configure()
    sys.path.insert(0,str(HERE.parent/"3eed_qwen_full_ordinary_validation_20261121"))
    from common import MODEL, REVISION as CHECKPOINT
    from run_full_qwen import batch_read, load_model

    assert CHECKPOINT==REVISION
    out = RUN/"talk2car"
    seal = base.read(out/"input-seal.json")
    source = out/"inputs.json"
    assert seal["inputs"]==base.digest(source)==base.digest(out/"inputs.json")
    frames = base.read(source)
    assert len(frames)==seal["queries"]
    assert all(r["rgb_sha"]==base.digest(Path(r["rgb"])) for r in frames)
    processor,model,limit = load_model(MODEL)
    replies = []
    for start in range(0,len(frames),8):
        group = frames[start:start+8]
        with torch.inference_mode():
            pred = {task:batch_read(processor,model,limit,group,task,Counter()) for task in ("2d","3d")}
        replies.extend(dict(uid=frame["uid"],answers={"2d":a,"3d":b}) for frame,a,b in
                       zip(group,pred["2d"],pred["3d"],strict=True))
        print(len(replies),"/",len(frames),flush=True)
    assert len(replies)==len(frames)
    base.write(out/"replies.json",replies)
    base.write(out/"reply-seal.json",dict(
        input=base.digest(out/"input-seal.json"),replies=base.digest(out/"replies.json"),
        reads=2*len(frames),revision=REVISION,ground_truth_read=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","infer"))
    {"prepare":prepare,"infer":infer}[parser.parse_args().phase]()
