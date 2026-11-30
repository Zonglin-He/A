"""Run the single-view LiDAR transfers of OVMono3D-GEO and VLM-Grounder."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.utils import shuffle
import torch

from rescore import RUN, base, validate_rows

ARMS = ("ovmono3d_geo_lidar", "vlm_grounder_projection_lidar")
COORDINATES = "3eed_raw_lidar_center_lwh_zyx_radians"
CHUNK = 64
FLIP = np.diag([1., -1., -1.])
SAM_CHECKPOINTS = {
    "vit_b": "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
    "vit_h": "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e",
}


def geo_box(camera_points, raw_from_camera):
    """OVMono3D-GEO PCA, iterative DBSCAN, and point AABB in the PCA frame."""
    if len(camera_points) < 2:
        return None
    points = camera_points @ FLIP
    offset = points.mean(0)
    direction = PCA(2).fit((points - offset)[:, [0, 2]]).components_[0]
    if not np.isfinite(direction).all():
        return None
    yaw = np.arctan2(direction[1], direction[0])
    pose = Rotation.from_rotvec([0., -yaw, 0.]).as_matrix()
    local = (points - offset) @ pose
    if len(local) > 40000:
        local = shuffle(local, random_state=42)[:40000]
    for eps in (.01, .02, .04, .08):
        if len(local) <= 100:
            break
        labels = DBSCAN(eps=eps, min_samples=100).fit_predict(local)
        clusters, counts = np.unique(labels, return_counts=True)
        keep = clusters[(clusters >= 0) & (counts > 100) & (counts >= .1 * len(local))]
        inlier = np.isin(labels, keep)
        if inlier.sum() > .5 * len(local):
            local = local[inlier]
            break
    lower, upper = local.min(0), local.max(0)
    dims = upper - lower
    if (dims <= 0).any():
        return None
    center_cam = (offset + pose @ ((lower + upper) / 2)) @ FLIP
    center = raw_from_camera[:3, :3] @ center_cam + raw_from_camera[:3, 3]
    axes = raw_from_camera[:3, :3] @ FLIP @ pose
    angles = Rotation.from_matrix(axes).as_euler("ZYX")
    return np.r_[center, dims, angles].tolist()


def vlm_mask(mask):
    """Use the author's 7 px erosion and largest-component filter."""
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((15, 15), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(eroded)
    if count <= 1:
        return eroded.astype(bool)
    return labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())


def vlm_box(points):
    """Apply the released 5-NN statistical filter and world-frame AABB."""
    if len(points) < 2:
        return None
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    _, keep = pcd.remove_statistical_outlier(nb_neighbors=5, std_ratio=1.0)
    if not keep:
        return None
    lower, upper = points[keep].min(0), points[keep].max(0)
    if (upper <= lower).any():
        return None
    return np.r_[(lower + upper) / 2, upper - lower, 0.].tolist()


def predict_frame(items, replies, sampler):
    from cray_simple import geometry as geo
    from live_2d import visible_rectangle
    from qwen_cache import input_key

    outputs = {item["uid"]: {"uid": item["uid"], "suffix": item["frame"]["suffix"],
                             "boxes": dict.fromkeys(ARMS)} for item in items}
    frame = items[0]["frame"]
    spec, size, camera_from_raw = geo.camera(frame)
    tasks = []
    for item in items:
        value = replies[input_key(item["frame"])]["2d"]["value"]
        if value is not None:
            rect = visible_rectangle(np.asarray(value) * np.tile(size, 2) / 1000., size)
            if rect is not None:
                tasks.append((item["uid"], rect))
    if not tasks:
        return outputs, 0
    pixels, camera = geo.raw_returns(frame, spec, size)
    if len(camera) < 2:
        return outputs, 0
    indices = np.floor(pixels).astype(int)
    indices = indices.clip(0, size - 1)
    raw_from_camera = np.linalg.inv(camera_from_raw)
    raw = geo.rigid_xyz(camera, raw_from_camera)
    with Image.open(frame["rgb"]) as file:
        sampler.set_image(np.asarray(file.convert("RGB")))
    for uid, rect in tasks:
        prompt = sampler.transform.apply_boxes(rect[None], sampler.original_size)
        prompt = torch.as_tensor(prompt, dtype=torch.float32, device=sampler.device)
        masks, scores, _ = sampler.predict_torch(None, None, prompt, multimask_output=True)
        masks = masks[0].cpu().numpy()
        best = int(scores[0].argmax().item())
        # OVMono3D-GEO uses mask index 2. VLM-Grounder's author script uses the best mask.
        use_geo = masks[2][indices[:, 1], indices[:, 0]]
        use_vlm = vlm_mask(masks[best])[indices[:, 1], indices[:, 0]]
        outputs[uid]["boxes"][ARMS[0]] = geo_box(camera[use_geo], raw_from_camera)
        outputs[uid]["boxes"][ARMS[1]] = vlm_box(raw[use_vlm])
    return outputs, len(tasks)


def pin_revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def run(sam_dir, sam_checkpoint, sam_type, limit):
    sys.addaudithook(base.blind)
    base.tf.configure()
    sys.path.insert(0, str(sam_dir))
    from segment_anything import SamPredictor, sam_model_registry

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(1)
    roster, inv = base.roster()
    replies, cache = base.replies(roster)
    if any(cache["absent"].values()):
        raise RuntimeError("The sealed Qwen 2D cache must cover each available observation.")
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / "single-view-plan.json"
    checkpoint_digest = base.digest(sam_checkpoint)
    if checkpoint_digest != SAM_CHECKPOINTS[sam_type]:
        raise ValueError(f"Unexpected SAM checkpoint digest for {sam_type}")
    plan = {
        "adapter": base.digest(Path(__file__)), "sam_git": pin_revision(sam_dir),
        "sam_sha256": checkpoint_digest, "sam_type": sam_type,
        "sam_precision": "bfloat16 autocast", "qwen_cache": cache, "input_sha256": inv["inputs"],
        "methods": list(ARMS), "labels_read": False,
        "depth": "measured, calibrated LiDAR",
        "grounding": "first frozen Qwen 2D box per language query",
    }
    if not limit:
        if path.exists() and base.read(path) != plan:
            raise RuntimeError("The scoring protocol or input changed after the plan was sealed.")
        base.write(path, plan)
    model = sam_model_registry[sam_type](checkpoint=str(sam_checkpoint)).to(device="cuda")
    sampler = SamPredictor(model)
    start = perf_counter()
    n, q = 0, 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for platform, rows in roster.items():
            batches, out = defaultdict(list), {}
            for row in rows:
                if row["missing"]:
                    out[row["uid"]] = dict(uid=row["uid"], suffix=row["frame"]["suffix"], boxes=dict.fromkeys(ARMS))
                else:
                    frame = row["frame"]
                    batches[(frame["rgb"], frame["points"], frame["suffix"])].append(row)
            batch_list = list(batches.values())
            for offset in range(0, len(batch_list), CHUNK):
                batch_path = RUN / "shards" / f"{platform}-{offset:05d}.json"
                if not limit and batch_path.exists():
                    shard = base.read(batch_path)
                    assert shard["plan"] == base.digest(path)
                    out.update(shard["rows"])
                    continue
                partial = {}
                end = min(offset + CHUNK, len(batch_list))
                for items in batch_list[offset:end]:
                    frame_rows, used = predict_frame(items, replies, sampler)
                    partial.update(frame_rows)
                    n, q = n + 1, q + used
                    if limit and n == limit:
                        print("Smoke:", n, "frames;", q, "prompts;", round(perf_counter() - start, 2), "s", flush=True)
                        print("Last frame output counts", {a: sum(v["boxes"][a] is not None for v in frame_rows.values())
                                                            for a in ARMS}, flush=True)
                        return
                batch_path.parent.mkdir(exist_ok=True)
                base.write(batch_path, dict(plan=base.digest(path), rows=partial))
                out.update(partial)
                print(platform, end, len(batch_list), "frames;", n, q, round(perf_counter() - start, 1), flush=True)
            for arm in ARMS:
                values = [dict(uid=item["uid"], suffix=item["frame"]["suffix"], box=out[item["uid"]]["boxes"][arm])
                          for item in rows]
                validate_rows(values, rows)
                target = RUN / arm / f"{platform}.json"
                target.parent.mkdir(exist_ok=True)
                base.write(target, values)
                base.write(target.with_suffix(".seal.json"), dict(
                    payload=base.digest(target), coordinate_system=COORDINATES,
                    labels_read=False, roster=inv["inputs"][f"{platform}-val"],
                    plan=base.digest(path), n=len(values)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam-dir", required=True, type=Path)
    parser.add_argument("--sam-checkpoint", required=True, type=Path)
    parser.add_argument("--sam-type", choices=("vit_b", "vit_h"), default="vit_b")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    run(args.sam_dir, args.sam_checkpoint, args.sam_type, args.limit)
