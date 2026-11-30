"""Exact nearest-center projection for an upright cuboid with fixed size and yaw."""
import numpy as np

EPS = 1e-8
DEPTH_MIN = .100001


def box_constraints(low, high):
    eye = np.eye(2)
    return np.r_[eye,-eye], np.r_[high,-low]


def closest_point(anchor, normals, bounds):
    """Find the nearest feasible point of a bounded 2D polytope, also allowing a line or a point."""
    lengths = np.linalg.norm(normals,axis=1)
    keep = lengths > 1e-12
    if np.any(bounds[~keep] < -EPS):
        return None
    a = normals[keep] / lengths[keep,None]
    b = bounds[keep] / lengths[keep]
    if np.all(a @ anchor <= b + EPS):
        return anchor.copy()

    # Projection onto a closed polygon is an orthogonal foot on an edge or a vertex.
    feet = anchor + (b - a @ anchor)[:,None] * a
    i,j = np.triu_indices(len(b),k=1)
    det = a[i,0]*a[j,1] - a[i,1]*a[j,0]
    valid = abs(det) > 1e-12
    i,j,det = i[valid],j[valid],det[valid]
    vertices = np.c_[(b[i]*a[j,1]-a[i,1]*b[j])/det,(a[i,0]*b[j]-b[i]*a[j,0])/det]
    trials = np.r_[feet,vertices]
    feasible = trials[np.all(trials @ a.T <= b + EPS,axis=1)]
    if not len(feasible):
        return None
    return feasible[np.argmin(np.sum((feasible-anchor)**2,axis=1))]


def visual_constraints(corners_at_anchor, basis, k, roi):
    """Require the projected corner envelope to contain the four visible ROI edges."""
    left, top, right, bottom = roi
    planes = np.array([k[0]-left*k[2], k[1]-top*k[2],
                       right*k[2]-k[0], bottom*k[2]-k[1]])
    # For each edge the extremal corner has the same center-translation term.
    bounds = -(corners_at_anchor @ planes.T).min(axis=0)
    depth_bound = corners_at_anchor[:,2].min() - DEPTH_MIN
    return np.r_[planes@basis,-basis[2:3]], np.r_[bounds,depth_bound]


def put_center(reference, axes, delta):
    moved = reference.copy()
    moved[:2] += axes[:2,:2] @ delta
    return moved


def contains_rectangle(corners_cam, calibration, rectangle):
    if corners_cam[:,2].min() <= .1:
        return None
    labels = corners_cam @ calibration.T
    xyz = labels[:,:2] / labels[:,2:3]
    bounds = np.r_[xyz.min(0),xyz.max(0)]
    slack = np.r_[rectangle[:2]-bounds[:2],bounds[2:]-rectangle[2:]]
    return bool((slack >= -1e-4).all())
