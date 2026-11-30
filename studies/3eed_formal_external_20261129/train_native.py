"""Train one official 3EED model using only the sealed source recording split."""
import argparse
from collections import Counter
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from native import DATA, NOUN, PLATFORMS, RUN, SOURCES, TABLE, configure, create_model, digest, read, write

BATCH = 24
EPOCHS = 100


def partition(source, folder):
    inventory = read(TABLE / "inventory.json")
    splits = folder / "splits"
    splits.mkdir(exist_ok=True)
    expected = {}
    for p in PLATFORMS if source == "union" else (source,):
        train = TABLE / "inputs" / f"{p}-train.json"
        val = TABLE / "inputs" / f"{p}-val.json"
        for name, path in (("train", train), ("val", val)):
            assert digest(path) == inventory["inputs"][f"{p}-{name}"]
        rows = read(train)
        target = {x["recording"] for x in read(val)}
        official = set((DATA / "splits" / f"{p}_train.txt").read_text().splitlines())
        record_sets = []
        for split, role in (("train", "train"), ("val", "calibration")):
            group = [r for r in rows if r["role"] == role]
            recordings = {r["recording"] for r in group}
            assert recordings <= official and not recordings & target
            record_sets.append(recordings)
            (splits / f"{p}_{split}.txt").write_text("\n".join(sorted(recordings)) + "\n")
            expected[p, split] = Counter((r["recording"] + "/" + r["frame_dir"], r["frame"]["text"])
                                         for r in group if "points" not in r["missing"])
        assert not record_sets[0] & record_sets[1]
    return splits, expected


def protect_records(allowed):
    def check(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, Path)):
            return
        from os import fsdecode

        path = Path(fsdecode(args[0]))
        if "labels-offline" in path.parts:
            raise PermissionError(f"Offline label store is inaccessible to trainer: {path}")
        if path.is_absolute() and path.is_relative_to(DATA):
            fields = path.relative_to(DATA).parts
            if len(fields) >= 3 and fields[:2] not in allowed:
                raise PermissionError(f"Recording outside this job's source split: {path}")
    sys.addaudithook(check)


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_loaders(source, splits, expected, smoke):
    from src.joint_det_dataset import Joint3DDataset

    platforms = PLATFORMS if source == "union" else (source,)
    platform_map = dict.fromkeys(platforms, 1)
    result = []
    for split in ("train", "val"):
        dataset = Joint3DDataset(dataset_dict=platform_map, test_dataset=platform_map,
                                 split=split, data_path=str(DATA), split_dir=str(splits),
                                 use_color=True, detect_intermediate=True)
        for p in platforms:
            seen = Counter((a["scan_id"], a["utterance"]) for a in dataset.annos if a["dataset"] == p)
            assert seen == expected[p, split], (p, split, sum(seen.values()), sum(expected[p, split].values()))
        if smoke:
            dataset.annos = dataset.annos[:BATCH]
        sampler = DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=split == "train")
        result.append(DataLoader(dataset, batch_size=BATCH, sampler=sampler, num_workers=4, pin_memory=True,
                                 worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(0),
                                 drop_last=split == "train"))
    return result


@torch.inference_mode()
def source_score(net, loader):
    from utils.eval_det import iou3d_rotated_vs_aligned

    net.eval()
    values = []
    loader.generator.manual_seed(0)
    for batch in loader:
        sentences = batch["utterances"]
        out = net(dict(point_clouds=batch["point_clouds"].cuda(non_blocking=True), text=sentences))
        post = ((out["last_proj_queries"] @ out["proj_tokens"].transpose(-1, -2)) / .07).softmax(-1)
        boxes = torch.cat((out["last_center"], out["last_pred_size"]), -1).cpu()
        offsets = net.tokenizer(sentences, padding="longest", return_offsets_mapping=True,
                                return_tensors="pt")["offset_mapping"]
        assert post.shape[-1] == offsets.shape[1]
        for probability, candidates, ofs, sentence, gt in zip(post.cpu(), boxes, offsets, sentences, batch["gt_bboxes"]):
            caption = sentence.removesuffix(" . not mentioned")
            match = NOUN.search(caption)
            if match:
                mask = (ofs[:, 1] > match.start()) & (ofs[:, 0] < match.end())
            else:
                mask = (ofs[:, 1] > ofs[:, 0]) & (ofs[:, 0] < len(caption))
            valid = torch.isfinite(candidates).all(-1) & (candidates[:, 3:] > 0).all(-1)
            if not mask.any() or not valid.any():
                values.append(0.)
                continue
            index = probability[:, mask].sum(-1).masked_fill(~valid, -1).argmax()
            iou, _ = iou3d_rotated_vs_aligned(gt[:1, :7], candidates[index:index + 1])
            values.append(float(iou[0, 0]))
    values = np.asarray(values)
    return dict(n=len(values), miou=float(values.mean()), acc25=float((values > .25).mean()),
                acc50=float((values > .5).mean()))


def store_checkpoint(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def train(source, smoke):
    torch.manual_seed(0)
    torch.cuda.set_device(0)
    np.random.seed(0)
    random.seed(0)
    folder = RUN / ("train-smoke" if smoke else "training") / source
    folder.mkdir(parents=True, exist_ok=True)
    dist.init_process_group("nccl", init_method=(folder / "rendezvous").as_uri(), rank=0, world_size=1)
    configure()
    from main_utils import BaseTrainTester
    from utils import get_scheduler

    setup_start = perf_counter()
    splits, expected = partition(source, folder)
    allowed = {(p, r) for p, _ in expected for r in
               (splits / f"{p}_train.txt").read_text().splitlines() + (splits / f"{p}_val.txt").read_text().splitlines()}
    protect_records(allowed)
    training, calibration = build_loaders(source, splits, expected, smoke)
    epochs = 1 if smoke else EPOCHS
    freq = 5 if source == "drone" else 10
    args = argparse.Namespace(lr=1e-4, lr_backbone=1e-3, text_encoder_lr=1e-5,
                              weight_decay=.0005, num_decoder_layers=6, query_points_obj_topk=4,
                              use_soft_token_loss=True, use_contrastive_align=True, max_epoch=EPOCHS,
                              lr_scheduler="step", lr_decay_epochs=[25, 26], lr_decay_rate=.1, warmup_epoch=-1)
    lock = dict(source=source, source_train_membership=digest(TABLE / "inventory.json"),
                splits={p.name: digest(p) for p in sorted(splits.glob("*.txt"))}, code=digest(Path(__file__)),
                native_code=digest(Path(__file__).with_name("native.py")), args=vars(args), batch=BATCH,
                fit_queries=len(training.dataset), calibration_queries=len(calibration.dataset),
                epochs=epochs, selection="held-source input-only Acc@50, mIoU tie-break",
                calibration_period=freq, fit_seed=0, precision="FP32", torch=str(torch.__version__),
                cuda=str(torch.version.cuda), hardware=torch.cuda.get_device_name())
    lock_path = folder / "lock.json"
    if lock_path.exists():
        assert read(lock_path) == lock
    else:
        write(lock_path, lock)
    net = create_model().cuda()
    loss_fn, criterion = BaseTrainTester.get_criterion(args)
    opt = BaseTrainTester.get_optimizer(args, net)
    scheduler = get_scheduler(opt, len(training), args)
    log_path = folder / "progress.json"
    recent = folder / "recent.pth"
    progress = []
    best = None
    start_epoch = 1
    if recent.exists():
        state = torch.load(recent, map_location="cpu", weights_only=True)
        assert state["lock"] == digest(lock_path)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.random.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        progress, best = state["progress"], state["best"]
        start_epoch = state["epoch"] + 1
    setup_seconds = perf_counter() - setup_start
    for epoch in range(start_epoch, epochs + 1):
        now = perf_counter()
        net.train()
        torch.cuda.reset_peak_memory_stats()
        training.sampler.set_epoch(epoch)
        training.generator.manual_seed(epoch)
        losses = []
        for iteration, batch in enumerate(training, 1):
            batch = BaseTrainTester._to_gpu(batch)
            opt.zero_grad()
            out = net(BaseTrainTester._get_inputs(batch))
            out.update(batch)
            loss, _ = BaseTrainTester._compute_loss(out, loss_fn, criterion, args)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .1)
            opt.step()
            scheduler.step()
            losses.append(float(loss.detach()))
            if iteration == 1 or iteration % 25 == 0:
                print(source, epoch, iteration, len(training), losses[-1], flush=True)
        torch.cuda.synchronize()
        entry = dict(epoch=epoch, fit_seconds=perf_counter() - now, steps=len(losses),
                     train_loss=float(np.mean(losses)), gpu_peak_allocated=torch.cuda.max_memory_allocated(),
                     gpu_peak_reserved=torch.cuda.max_memory_reserved())
        if epoch % freq == 0 or epoch == epochs:
            clock = perf_counter()
            score = source_score(net, calibration)
            key = [score["acc50"], score["miou"]]
            entry.update(calibration=score, calibration_seconds=perf_counter() - clock)
            if best is None or key > best["key"]:
                candidate = folder / f"epoch-{epoch}.pth"
                store_checkpoint(candidate, dict(model=net.state_dict(), epoch=epoch))
                best = dict(key=key, name=candidate.name, epoch=epoch)
        progress.append(entry)
        store_checkpoint(recent, dict(model=net.state_dict(), optimizer=opt.state_dict(),
                                      scheduler=scheduler.state_dict(), epoch=epoch, lock=digest(lock_path),
                                      torch_rng=torch.random.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                                      progress=progress, best=best))
        write(log_path, progress)
        print(entry, flush=True)

    best_path = folder / "best.pth"
    best_path.unlink(missing_ok=True)
    best_path.hardlink_to(folder / best["name"])
    write(folder / "complete.json", dict(checkpoint=digest(best_path), lock=digest(lock_path),
          fit_queries=len(training.dataset), calibration_queries=len(calibration.dataset), setup_seconds=setup_seconds,
          best=best, progress=progress, kind="Smoke" if smoke else "Matched Reproduction",
          fit_gpu_hours=sum(x["fit_seconds"] for x in progress) / 3600,
          source_calibration_gpu_hours=sum(x.get("calibration_seconds", 0.) for x in progress) / 3600))
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--smoke", action="store_true")
    opt = parser.parse_args()
    train(opt.source, opt.smoke)
