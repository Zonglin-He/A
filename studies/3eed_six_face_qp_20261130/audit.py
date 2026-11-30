"""Recompute support under prior perturbations and measure single-worker CPU latency."""
from time import perf_counter

import numpy as np

from six_face import FACTORS, HERE, base, bind, lite, predict_set
from panels import PLATFORMS, read_inputs
from reconstruct import scaled


def main():
    from mechanism_inputs import init_worker

    init_worker()
    from trace_pairs import clipped_residual, first_depth
    panels, _ = read_inputs()
    result = dict(queries_per_platform=36, warmup_queries_per_platform=4, cpu_workers=1,
                  scope="cached Qwen to final box, including LiDAR I/O; no offline audits or labels",
                  prediction_path={})
    for platform in PLATFORMS:
        cases = panels[platform]
        selected = np.linspace(0, len(cases) - 1, 40, dtype=int)
        elapsed = {"Lite-B": [], "Six-face QP": []}
        eligible = 0
        ray_counts = np.zeros(4, dtype=int)
        ray_cost = np.zeros(2)
        for j, idx in enumerate(selected):
            item = cases[idx]
            frame, replies = item["frame"], item["answers"]
            names = list(elapsed)
            if j % 2:
                names.reverse()
            for name in names:
                start = perf_counter()
                if name == "Lite-B":
                    nominal_lite = lite.predict_analytic(frame, replies)["box"]
                else:
                    candidate = predict_set(frame, replies, (1.,))
                elapsed[name].append(1000 * (perf_counter() - start))
            assert nominal_lite == item["previous"]
            if j < 4:
                continue
            if candidate["support"]:
                eligible += 1
            for f in FACTORS:
                if f != 1.:
                    changed = predict_set(frame, scaled(replies, f), (1.,))
                    assert candidate["support"] == changed["support"]
                    assert candidate["support_digest"] == changed["support_digest"]
            if candidate["support"] and nominal_lite is not None and candidate["boxes"]["1.0"] is not None:
                scene, _ = lite.prepare(frame, replies, None)
                g = scene.evidence.g
                world = g.rigid_xyz(scene.rays, np.linalg.inv(scene.transform))
                ids, _ = bind(scene.uv, scene.rays, world, scene.window, g.regions.terrain)
                assert len(ids) == candidate["support"]
                rays = scene.rays[ids]
                d0 = first_depth(np.asarray(nominal_lite), rays, scene.transform)
                d1 = first_depth(np.asarray(candidate["boxes"]["1.0"]), rays, scene.transform)
                hits = (d0 > 0) & (d1 > 0)
                diff = np.abs(d0 - d1)
                ray_counts += (len(rays), np.count_nonzero((d0 > 0) != (d1 > 0)),
                               np.count_nonzero(hits), np.count_nonzero(hits & (diff <= .02)))
                ray_cost += [clipped_residual(d, rays[:, 2], .50).sum() for d in (d0, d1)]
        total, mismatched, both_hit, close = map(int, ray_counts)
        result["prediction_path"][platform] = dict(support_identity_matches=36, nonempty_support=eligible,
            matched_support_rays=dict(total=total, differing_hit_status=mismatched, both_hit=both_hit,
                                      within_2cm_when_both_hit=close, mean_loss=(ray_cost / total).tolist()),
            elapsed_ms={k: {key: float(fn(times[4:])) for key, fn in (
                ("median", np.median), ("p90", lambda x: np.quantile(x, .90)))} for k, times in elapsed.items()})
    base.write(HERE / "audit-results.json", result)


if __name__ == "__main__":
    main()
