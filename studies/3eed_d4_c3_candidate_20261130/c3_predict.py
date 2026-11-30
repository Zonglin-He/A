"""Standalone adapter for the frozen C3 predictor and its D4/C4 controls."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_study(name, relative):
    spec = spec_from_file_location(name,HERE.parent/relative)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


local = load_study("c3_frozen_local_alignment","3eed_d4_local_alignment_20261130/study.py")
edges = load_study("c3_frozen_image_edges","3eed_d4_signed_image_edges_20261130/study.py")
base = local.base


def predict_all(frame,replies):
    from run_templates import fit_region
    from trace_pairs import box_axes

    base.tf.configure()
    item = dict(frame=frame,uid=frame["uid"])
    scene,span,ids = local.bbox_scene(item,replies)
    native = None if scene is None else scene.fallback[0]
    baseline = dict(suffix=frame["suffix"],boxes=dict(D4=native,reference_size=None))
    signal = {}
    if scene is not None and len(ids):
        regions = local.depth_regions(scene.evidence,scene.spec,scene.size,scene.window,span,1)
        if regions:
            result = fit_region(scene,regions[0])
            baseline["boxes"].update(D4=result["box"],reference_size=result["reference"])
            k,_,dist,_ = scene.spec.validated()
            box = np.asarray(result["box"])
            axes = box_axes(result["reference"][6])
            camera = edges.projection(box,axes,scene.transform)
            rectangle = edges.envelope(camera,k)
            if rectangle is not None and not np.any(dist) and np.allclose(k[2],[0,0,1]):
                roi=scene.window
                scale=np.tile(roi[2:]-roi[:2],2)
                jac=edges.edge_jacobian(camera,scene.transform[:3,:3]@axes[:,:2],k)
                block=edges.gradients(rectangle[None],jac,roi,scale,scene.size)
                signal=dict(roi=roi,size=scene.size,transform=scene.transform,calibration=k,
                            base_axes=axes,blocks=dict(completed=block))
    return local.predict_row((item,replies,baseline,signal))


def predict(frame,replies):
    value=predict_all(frame,replies)
    return dict(box=value["boxes"]["C3"],local=bool(value["selected"].get("C3",{}).get("alpha",0.)))
