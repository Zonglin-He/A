"""Summarize query-matched point-readout availability and support changes."""
import json
import statistics

from read_points import RUN
PLATFORMS = ("waymo", "drone", "quad")
M = statistics.mean

def aggregate(rows):
    both = [r for r in rows if r["k"] > 1 and r["selected_points"] and r["shuffled_points"]]
    competitive = [r for r in both if r["best_window_hits"]]
    both_visible = [r for r in both if r["point_geometry"] is not None and r["wrong_point_geometry"] is not None]
    care = [r for r in rows if r["k"] > 1 and r["best_window_hits"]]
    result = dict(both_n=len(both), both_visible_n=len(both_visible),
                  both_competitive_n=len(competitive), all_competitive_n=len(care), arms={})
    for arm in ("D4", "E7", "E8", "E8-shuffled"):
        data = result["arms"][arm] = dict(
            matched_miou=100*M(r["official"][arm] for r in both),
            matched_acc50=100*M(r["official"][arm] > .5 for r in both),
            matched_pairwise=100*M(r["candidates"][arm]["pairwise"] for r in competitive
                                   if r["candidates"][arm]["pairwise"] is not None),
            matched_gt_hit_count=M(r["support"][arm]["hits"] for r in competitive),
            gt_support_better=sum(r["support"][arm]["hits"] > r["support"]["D4"]["hits"] for r in care),
            gt_support_worse=sum(r["support"][arm]["hits"] < r["support"]["D4"]["hits"] for r in care),
            acc50_rescue=sum(r["official"][arm] > .5 >= r["official"]["D4"] for r in rows),
            acc50_harm=sum(r["official"]["D4"] > .5 >= r["official"][arm] for r in rows),
        )
        if arm != "D4":
            field = {"E7":("point_geometry","center_to_truth"),
                     "E8":("point_geometry","normalized_to_truth"),
                     "E8-shuffled":("wrong_point_geometry","normalized_to_truth")}[arm]
            data["matched_distance"] = 100*M(r[field[0]][field[1]] for r in both_visible)
    return result

platforms = {p: json.loads((RUN / f"{p}.scores.json").read_text()) for p in PLATFORMS}
data = {p: aggregate(rows) for p, rows in platforms.items()}
data["pooled"] = aggregate([r for rows in platforms.values() for r in rows])
print(json.dumps(data, indent=2))
