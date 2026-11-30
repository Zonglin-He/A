"""Compare both selector rules at identical intervention counts per platform."""
from pathlib import Path

import numpy as np

from run_crosscheck import BASE, FACTORS, HERE, PLATFORMS, RUN, paired


def select_fit(rows, f):
    chosen = set()
    for p in {r["platform"] for r in rows}:
        group = [r for r in rows if r["platform"] == p]
        n = sum(r["decisions"][f]["Cross-both"] != "Fixed" for r in group)
        eligible = [(r["audit"][f][r["decisions"][f]["Fit-rank"]]["full"]["gain"], r["uid"])
                    for r in group if r["decisions"][f]["Fit-rank"] != "Fixed"]
        assert len(eligible) >= n
        chosen.update(uid for _, uid in sorted(eligible, key=lambda x: (-x[0], x[1]))[:n])
    return chosen


def describe(rows):
    result = {}
    for factor in FACTORS:
        f = str(factor)
        chosen = select_fit(rows, f)
        accepted = np.asarray([r["decisions"][f]["Cross-both"] != "Fixed" for r in rows], bool)
        same_budget = np.asarray([r["uid"] in chosen for r in rows], bool)
        assert int(accepted.sum()) == int(same_budget.sum())
        result[f] = dict(changed=len(chosen))
        for metric in ("official", "oriented"):
            if metric not in rows[0]:
                continue
            fixed = np.asarray([r[metric][f"Fixed@{f}"] for r in rows])
            fit = np.asarray([r[metric][f"Fit-rank@{f}"] for r in rows])
            cross = np.asarray([r[metric][f"Cross-both@{f}"] for r in rows])
            matched = np.where(same_budget, fit, fixed)
            result[f][metric] = dict(full_fit_rate_miou=100 * float(fit.mean()),
                                     matched_fit_miou=100 * float(matched.mean()),
                                     cross_miou=100 * float(cross.mean()),
                                     matched_fit_harmed=int(((matched - fixed) < -.01).sum()),
                                     cross_harmed=int(((cross - fixed) < -.01).sum()),
                                     matched_fit_improved=int(((matched - fixed) > .01).sum()),
                                     cross_improved=int(((cross - fixed) > .01).sum()),
                                     cross_minus_matched_fit=paired(cross - matched, rows))
    return result


def main():
    previous = BASE.read(HERE / "results.json")
    assert previous["seal"] == BASE.digest(RUN / "predictions.seal.json")
    scored = {p: BASE.read(RUN / f"{p}.scored.json") for p in PLATFORMS}
    scored["3EED"] = [r for p in PLATFORMS for r in scored[p]]
    BASE.write(HERE / "coverage-results.json", dict(
        code=BASE.digest(Path(__file__)), crosscheck_results=BASE.digest(HERE / "results.json"),
        design="per platform, equal counts determined by unlabeled Cross-both decisions",
        panels={p: describe(rows) for p, rows in scored.items()}))


if __name__ == "__main__":
    main()
