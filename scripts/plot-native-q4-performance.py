#!/usr/bin/env python3
"""Render the README throughput figure from the published benchmark manifest."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter


RESULTS = Path(__file__).resolve().parents[1] / "docs/results/native-q4-recheck-2026-12-02"
SERIES = {
    "smart41": "#08776e",
    "ik-iq4-k-r4-smart41-map": "#5659ac",
    "llama-iq4-nl-smart41-map": "#b34e16",
}
INK = "#182f3f"
MUTED = "#4b606d"
GRID = "#dce4e8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RESULTS / "performance.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "cpu-performance.png")
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    payloads = {data["cases"][case]["payload_bytes"] for case in SERIES}
    if len(payloads) != 1:
        raise ValueError("The chart requires equal tensor payloads for all three engines")
    payload_mb = payloads.pop() / 1e6
    measured = datetime.fromisoformat(data["raw_series"]["b1-p512"]["utc"][:10])

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.facecolor": "white"})
    fig = plt.figure(figsize=(11.6, 6.35), facecolor="white")
    fig.text(.028, .925, "Qwen3.5-0.8B on CPU", fontsize=24, weight="bold")
    fig.text(.03, .866, f"{data['host']}   ·   {data['threads']} threads   ·   "
             f"{payload_mb:,.2f} MB of tensor weights per checkpoint", fontsize=12, color=MUTED)
    for y in (.820, .468, .115):
        fig.add_artist(Line2D([.03, .97], [y, y], transform=fig.transFigure,
                              color=GRID, linewidth=.9))

    def panel(left, bottom, heading, workload, metric, ticks, limit, show_labels):
        ax = fig.add_axes([left, bottom, .323, .201])
        ax.set_title(heading, loc="left", fontsize=14, fontweight="bold", color=INK, pad=11)
        ax.set_axisbelow(True)
        ax.set_xlim(0, limit)
        ax.set_ylim(-.48, 2.48)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(axis="x", colors=MUTED, labelsize=9.5, length=0, pad=4)
        ax.grid(axis="x", color=GRID, linewidth=.75)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row, (case, color) in enumerate(SERIES.items()):
            y = 2 - row
            rate = data["median"][case][workload][metric]
            ax.barh(y, rate, height=.42, color=color, zorder=2)
            ax.annotate(f"{rate:,.1f}", (rate, y), xytext=(5, 0), textcoords="offset points",
                        ha="left", va="center", color=INK, weight="bold", fontsize=11)
            if show_labels:
                # Align the shared engine labels with both panels in this row.
                y_fig = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
                info = data["cases"][case]
                engine = "Native engine" if case == "smart41" else info["engine"]
                fig.text(.03, y_fig + .012, engine, fontsize=11.6, va="center",
                         fontweight="bold", color=color)
                fig.text(.03, y_fig - .017, info["checkpoint"], fontsize=9.1, va="center", color=MUTED)

    panel(.227, .535, "Decode · 1 request", "b1-p512", "decode_tok_s",
          [0, 40, 80, 120], 145, True)
    panel(.635, .535, "Decode · 16 requests", "b16-p512", "decode_tok_s",
          [0, 200, 400, 600], 760, False)
    for left, length, show_labels in [(.227, 512, True), (.635, 4096, False)]:
        panel(left, .181, f"Prefill · {length:,}-token prompt", f"b1-p{length}", "prefill_tok_s",
              [0, 1000, 2000, 3000, 4000], 5000, show_labels)

    fig.text(.03, .066, f"Tokens/s   ·   Median of {data['runs']} runs after "
             f"{data['warmup_runs']} warmup   ·   16-request decode is total throughput.",
             color=MUTED, fontsize=10)
    fig.text(.97, .066, measured.strftime("%d %b %Y"), ha="right", color=MUTED, fontsize=10)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
