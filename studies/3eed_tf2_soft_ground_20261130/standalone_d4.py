"""Build the D4 prediction from target replies and LiDAR, without ground cues."""
from dataclasses import replace

import numpy as np

from window_arms import d3
from depth_entry import LocalEvidence, LocalGroundHeight, choose, fallback, prepare


class UngroundedEvidence(LocalEvidence):
    def ground_scene(self, spec, size):
        self.ground = LocalGroundHeight(np.empty((0, 3)), np.empty((0, 3)), None)
        return self.ground

    def foreground(self, xyz, ground, cut):
        self.audit["fg_sites"] += len(xyz)
        return np.ones(len(xyz), dtype=bool)


def predict(frame, replies):
    """Reuse the original unweighted window, followed by the TF2 fit."""
    d3.base.tf.configure()
    scene, span = prepare(frame, replies, None)
    if scene is None:
        return fallback(None, "missing_3d")
    evidence = UngroundedEvidence(frame, None)
    evidence.raw = scene.evidence.raw
    return choose(replace(scene, evidence=evidence), span)
