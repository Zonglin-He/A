"""Inference-only operations matching the frozen extent feature and weight layouts."""
from dataclasses import dataclass
from math import pi

import cv2
import numpy as np
import torch
from torch import nn

from cray_simple import MIN_RETURNS, axial, completed_dimensions, geometry, region_catalog
from geometry_models import exact_iou
from physical_readout import axes, coordinates, silhouette_polygon
from verifier import DROP, WIDTH, RelativeVerifier


@dataclass(frozen=True)
class Region:
    points: np.ndarray
    ground: np.ndarray
    selection: np.ndarray | None


def ranked_regions(sample, ground, scales, returns, inside, selection):
    radii, assigned, births = region_catalog(sample, ground, scales)
    if not len(births) or not inside.any():
        return []
    votes = geometry.transfer(sample, returns, radii, assigned, births)
    scene, central = votes[:, :len(inside)], votes[:, len(inside):]
    window = scene[:, inside]
    n = len(births)
    exposures = np.bincount(scene[scene >= 0], minlength=n)
    hits = np.bincount(window[window >= 0], minlength=n)
    centers = np.bincount(central[central >= 0], minlength=n)
    allowed = np.flatnonzero((centers >= MIN_RETURNS) & (hits > 0))
    if not len(allowed):
        return []
    scores = hits[allowed].astype(float)**2 / exposures[allowed]
    top = allowed[np.argsort(-scores, kind="stable")[:3]]
    held = None if selection is None else geometry.transfer(sample, selection, radii, assigned, births)
    return [Region(sample[assigned[births[i]] == i], ground,
                   None if held is None else held[births[i]] == i) for i in top]


def pca_heading(points, ground, prior):
    measured = geometry.regions.measured_box(points, ground)
    spans = completed_dimensions(measured[3:6], prior)
    return axial(measured[6] + (pi/2 if spans[1] > spans[0] else 0.))


def box_key(box):
    box = np.asarray(box).copy()
    if box[3] < box[4]:
        box[[3, 4]] = box[[4, 3]]
        box[6] += pi/2
    yaw = box[6]
    if abs(box[3] - box[4]) <= 1.e-8:
        yaw *= 2
    return tuple(np.r_[box[:6], np.cos(2*yaw), np.sin(2*yaw)].round(8))


def point_features(box, frame, points):
    local = ((points - box[:3]) @ frame) / box[3:6]
    radius = np.max(abs(local), axis=1)
    close = radius <= .75
    if not close.any():
        return np.zeros(4)
    inside = radius[close] <= .50
    shell = inside & (radius[close] >= .38)
    return np.r_[inside.mean(), shell.mean(), np.ptp(local[close, :2], axis=0)]


def ray_features(box, frame, rays, eye, depth):
    if not len(rays):
        return np.zeros(3)
    directions = rays @ frame
    center = (eye - box[:3]) @ frame
    half = box[3:6]/2
    parallel = abs(directions) <= 1.e-12
    denom = np.where(parallel, 1., directions)
    left, right = (-half-center)/denom, (half-center)/denom
    near = np.where(parallel, -np.inf, np.minimum(left, right)).max(1)
    far = np.where(parallel, np.inf, np.maximum(left, right)).min(1)
    hit = (near > 0) & (far >= near) & ~(parallel & (abs(center) > half)).any(1)
    if not hit.any():
        return np.zeros(3)
    scale = max(.10, .5*min(box[3:5]))
    residual = abs(near[hit] - depth[hit])/scale
    huber = np.where(residual <= 1., .5*residual**2, residual-.5)
    return np.r_[hit.mean(), huber.mean(), (hit & (depth > far + .15*scale)).mean()]


def image_features(box, case):
    hull = silhouette_polygon(box, case)
    if hull is None or len(hull) < 3:
        return np.zeros(3)
    full = np.r_[hull.min(0), hull.max(0)]
    rect = np.clip(full, 0, np.tile(case["size"], 2))
    if np.min(rect[2:] - rect[:2]) < 2:
        return np.zeros(3)
    window = np.asarray(case["window"])
    overlap = np.maximum(np.minimum(rect[2:], window[2:]) - np.maximum(rect[:2], window[:2]), 0.).prod()
    area = np.prod(rect[2:] - rect[:2])
    target = np.prod(window[2:] - window[:2])
    fill = cv2.contourArea(hull)/max(np.prod(full[2:] - full[:2]), 1.e-9)
    return np.r_[overlap/np.maximum(area+target-overlap, 1.e-9), np.log(area/target), fill]


def describe_pool(case, pool, light):
    boxes = np.asarray(pool)
    transform = np.linalg.inv(case["transform"])
    returns = coordinates(case["selection"])
    rays = (returns/returns[:, 2:]) @ transform[:3, :3].T
    support = coordinates(case["measured"])
    frames = np.asarray([axes(b[6]) for b in boxes])
    nodes = np.asarray([
        np.r_[point_features(b, frame, support),
              ray_features(b, frame, rays, transform[:3, 3], returns[:, 2]),
              image_features(b, case), np.log(b[3:6]/case["prior"]), np.cos(2*(b[6]-case["yaw"]))]
        for b, frame in zip(boxes, frames, strict=True)
    ], np.float32)
    n = len(boxes)
    ref = slice(0, 1) if light else slice(None)
    l = len(boxes[ref])
    center, span, yaw = boxes[:, :3], boxes[:, 3:6], boxes[:, 6]
    raw = torch.as_tensor(boxes, dtype=torch.float64)
    iou = exact_iou(raw[ref].repeat_interleave(n, 0), raw.repeat(l, 1)).reshape(l, n).numpy()
    local = ((center[None] - center[ref, None]) @ frames[ref])/span[ref, None]
    edges = np.concatenate((iou[..., None], local, np.log(span[None]/span[ref, None]),
                            np.cos(2*(yaw[None]-yaw[ref, None]))[..., None]), axis=-1)
    return nodes, (edges[0] if light else edges).astype(np.float32)


class ExtentRanker(RelativeVerifier):
    def __init__(self):
        super().__init__()
        self.embedding[0] = nn.LayerNorm(14)
        self.embedding[1] = nn.Linear(14, WIDTH)
        self.layers = self.layers[:1]
        layer = self.layers[0]
        layer.edge_bias = nn.Linear(8, layer.edge_bias.out_features)
        layer.edge_value = nn.Linear(8, WIDTH)
        del self.gate

    def forward(self, nodes, edges, valid):
        x = self.layers[0](self.embedding(nodes), edges, valid)
        return self.rank(self.final(x)).squeeze(-1)


class AnchorRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.LayerNorm(24), nn.Linear(24, WIDTH), nn.GELU(),
                                 nn.Dropout(DROP), nn.Linear(WIDTH, WIDTH))
        self.score = nn.Sequential(nn.LayerNorm(2*WIDTH), nn.Linear(2*WIDTH, WIDTH), nn.GELU(),
                                   nn.Dropout(DROP), nn.Linear(WIDTH, 1))

    def forward(self, nodes, edges, valid):
        residual = torch.linalg.vector_norm(nodes[..., 10:13], dim=-1, keepdim=True)
        nodes = torch.cat((nodes[..., [0, 1, 4, 5, 6, 7]], residual, nodes[..., 13:14]), dim=-1)
        anchor = nodes[:, :1].expand_as(nodes)
        z = self.phi(torch.cat((nodes, anchor, edges), dim=-1))
        mean = (z*valid[..., None]).sum(1, keepdim=True)/valid.sum(1)[:, None, None]
        return self.score(torch.cat((z, mean.expand_as(z)), dim=-1)).squeeze(-1)
