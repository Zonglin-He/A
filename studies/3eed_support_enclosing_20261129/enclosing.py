"""Replace only Lean Shared Extent's upright reference dimensions."""
from unittest.mock import patch

import numpy as np


def reference(points, terrain, upright, yaw, eye):
    from cray_simple import anchor, horizontal_axes

    local=np.c_[points[:,:2]@horizontal_axes(yaw).T, points[:,2]]
    lower,upper=local.min(0),local.max(0)
    original=anchor(lower,upper,upright,yaw,eye,terrain)
    bottom=original[2]-upright[2]/2
    dimensions=np.maximum(upright,np.r_[upper[:2]-lower[:2],upper[2]-bottom])
    if np.array_equal(dimensions,upright):
        return original
    enlarged=anchor(lower,upper,dimensions,yaw,eye)
    enlarged[2]=bottom+dimensions[2]/2
    return enlarged


def covered(points, box):
    from cray_simple import horizontal_axes

    local=np.c_[(points[:,:2]-box[:2])@horizontal_axes(box[6]).T,points[:,2]-box[2]]
    return int((np.abs(local)<=box[3:6]/2+1.e-8).all(axis=1).sum())


def pool(frame,replies,key,*,audit=False,enlarged=True,diagnostics=None):
    import lean
    from param_calibration import pool as calibrated

    build=reference if enlarged else lean.pose_box
    if diagnostics is not None:
        def track(points,ground,prior,yaw,eye):
            box=build(points,ground,prior,yaw,eye)
            inside=covered(points,box)
            assert not enlarged or inside==len(points)
            diagnostics.append(dict(points=len(points),inside=inside,volume=float(np.prod(box[3:6]))))
            return box
    else:
        track=build
    with patch.object(lean,"pose_box",track):
        return calibrated(frame,replies,key,audit=audit)
