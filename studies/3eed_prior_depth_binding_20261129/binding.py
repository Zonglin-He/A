"""Swap only the support binder and optional terrain in the frozen generator."""
from functools import partial
from unittest.mock import patch

import numpy as np

from cray_simple import FOUR_SCALES, MIN_RETURNS
from extent_core import Region
from geometry import cook_rotation
import geometry_trial as shared
from hierarchy import ranked_tree

ARMS=("ground_free","depth_binding","joint_simple")
UNGROUNDED=np.array([0.,0.,-np.inf])
MIN_SUPPORT=8


def depth_windows(depths, width):
    """Greedy nonoverlapping sets of in-window fit returns, largest count first."""
    order=np.argsort(depths,kind="stable")
    for _ in range(3):
        if len(order)<MIN_SUPPORT:
            break
        depth=depths[order]
        right=0
        left_best=right_best=0
        for left, start in enumerate(depth):
            while right<len(depth) and depth[right]<=start+width:
                right+=1
            if right-left>right_best-left_best:
                left_best,right_best=left,right
        if right_best-left_best<MIN_SUPPORT:
            break
        yield order[left_best:right_best],depth[left_best]
        order=np.r_[order[:left_best],order[right_best:]]


def fit_points(scan,isolated):
    g=shared.g
    return g.fit_sample(scan.frame,scan.spec,scan.size)[0] if isolated else g.model_sample(scan.frame)


def depth_regions(scan,ground,width,isolated):
    g=shared.g
    cells=(scan.uv[scan.picks]//4).astype(np.int64)
    ids=scan.picks[g.reserve(cells)==0][scan.fit_window]
    point=scan.fit_xyz[:len(scan.fit_window)][scan.fit_window]
    if np.isfinite(ground).all():
        filter_=point[:,2]-point[:,:2]@ground[:2]-ground[2]>.20
        ids,point=ids[filter_],point[filter_]
    elif ground is not UNGROUNDED:
        return []
    depths=scan.returns[ids,2]
    held=scan.returns[np.r_[scan.selected,scan.held],2] if isolated else None
    result=[]
    for indices,start in depth_windows(depths,width):
        selection=None if held is None else (held>=start)&(held<=start+width)
        result.append(Region(point[indices],ground,selection))
    return result


def bind(scan, *, isolated, arm, width, counters):
    counters["binding_calls"]+=1
    if len(scan.central)<MIN_RETURNS:
        return []
    g=shared.g
    if arm=="ground_free":
        sample=fit_points(scan,isolated)
        if len(sample)<9:
            return []
        counters["hierarchy_calls"]+=1
        rays=scan.ray_xyz if isolated else None
        # The lower-plane sentinel admits every finite point and disables ground extension.
        return ranked_tree(sample,UNGROUNDED,FOUR_SCALES,scan.fit_xyz,scan.fit_window,rays)
    ground=UNGROUNDED
    if arm=="depth_binding":
        sample=fit_points(scan,isolated)
        if len(sample)<9:
            return []
        counters["terrain_calls"]+=1
        ground=g.regions.terrain(sample)
    counters["depth_search_calls"]+=1
    return depth_regions(scan,ground,width,isolated)


def pool(frame,replies,*,arm):
    assert arm in ARMS
    raw=replies["3d"]["value"]
    width=None
    if raw is not None and arm!="ground_free":
        width=float(abs(cook_rotation(raw)[2])@np.asarray(raw[3:6]))
        assert np.isfinite(width) and width>0
    counters=dict(binding_calls=0,hierarchy_calls=0,depth_search_calls=0,terrain_calls=0)
    with patch.object(shared,"bind",partial(bind,arm=arm,width=width,counters=counters)):
        boxes,case,base,stats=shared.pool(frame,replies,arm="extent")
    return boxes,case,base,stats|counters
