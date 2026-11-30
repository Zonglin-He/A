"""Render paired perturbation results from the recorded full-panel scores."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FACTORS = (.75, 1., 1.25)
METHODS = ("Lite-B", "Evidence", "Six-face QP")
COLORS = ("#3d5166", "#a26519", "#1b766f")


def render(png):
    result = json.loads((HERE / "results.json").read_text())["panels"]["3EED"]
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 12,
                         "axes.labelweight": "bold", "axes.titleweight": "bold",
                         "svg.fonttype": "none"})
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 4.25), layout="constrained")
    ax, response, log_error = axs
    for method, color, style, marker in zip(METHODS, COLORS, ("--", ":", "-"), ("o", "s", "D"), strict=True):
        vals = [result["official"][f"{method}@{f:g}"]["miou"] for f in FACTORS]
        ax.plot(FACTORS, vals, color=color, linestyle=style, marker=marker, linewidth=2, label=method)
    ax.set(title="(a) 3EED grounding", ylabel="Official mIoU (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncols=2, fontsize=10.5, frameon=False)
    groups = (("high", "High precision"), ("weak_or_null", "Weak or null"))
    for (group, label), color, marker, linestyle in zip(
            groups, (COLORS[2], COLORS[1]), ("D", "s"), ("-", "--"), strict=True):
        if group not in result["spectral"]:
            continue
        data = result["spectral"][group]
        response.plot(FACTORS, data["mean_abs_log_response_pct"], color=color, marker=marker,
                      linestyle=linestyle, linewidth=2, label=f"{label} ({data['axes']:,} axes)")
        log_error.plot(FACTORS, data["median_abs_log_error_pct"], color=color, marker=marker,
                       linestyle=linestyle, linewidth=2)
    response.set(title="(b) Prior dependence", ylabel="Mean absolute log size change ×100")
    response.legend(loc="upper center", bbox_to_anchor=(.5, -.24), fontsize=10.5, frameon=False)
    log_error.set(title="(c) Extent error", ylabel="Median absolute log size error ×100")
    for axis in axs:
        axis.set_xticks(FACTORS, ("0.75×", "1.00×", "1.25×"))
        axis.set_xlabel("Qwen dimension multiplier")
        axis.grid(axis="y", color="#e0e4e8")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "prior-sensitivity.svg", metadata={"Date": None})
    if png:
        fig.savefig(png, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", type=Path)
    render(parser.parse_args().png)
