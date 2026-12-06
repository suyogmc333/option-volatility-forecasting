"""Plot the two forecast comparisons from the study's aggregate CSVs."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator


PAPER = "#FCFAF5"
INK = "#252621"
BLUE = "#244E86"
HISTORY = "#795033"
DIM = "#58584F"
RULE = "#C9C5B9"


def draw(directory, output):
    groups = pd.read_csv(directory / "by_event.csv").set_index("event").loc[[0, 1]]
    contrasts = pd.read_csv(directory / "comparisons.csv")
    fits = contrasts.loc[contrasts.policy.eq("exclude boundary")].set_index("comparison")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": DIM, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig = plt.figure(figsize=(9.4, 8.45), facecolor=PAPER)
        def caption(x, y, s, **kwargs):
            return fig.text(x, y, s, va="center", **kwargs)

        def rule(y):
            fig.add_artist(plt.Line2D([.07, .93], [y, y], transform=fig.transFigure, color=RULE, lw=.8))

        caption(.07, .96, "SUYOG MC", weight="bold", size=10)
        caption(.93, .96, "U.S. equity options   /   2021–2025", ha="right", size=10)
        rule(.935)
        caption(.07, .875, "Earnings and forecast accuracy", family="DejaVu Serif", size=29)
        caption(.07, .816, "After scaling for volatility, the options forecast still had a smaller observed lead around earnings.", size=11)
        caption(.07, .743, "Mean absolute log error", weight="bold", size=12)
        caption(.93, .743, "Lower is better  ·  |log(forecast / outcome)|", ha="right", color=DIM, size=9)

        ax = fig.add_axes([.07, .407, .86, .285], facecolor=PAPER)
        ax.set(xlim=(-.53, 1.48), ylim=(.20, .325))
        ax.axis("off")
        hist = groups.hv60_mae.to_numpy()
        option = groups.iv_mae.to_numpy()
        # Two categories on the x-axis. The shaded distance is the difference in errors.
        ax.fill_between([0, 1], option, hist, color="#E1E8EC")
        for i in [0, 1]:
            ax.vlines(i, option[i], hist[i], color="#77818A", linewidth=.9)
        for values, color, marker, name in [(hist, HISTORY, "s", "60-day history"),
                                            (option, BLUE, "o", "Option midpoint")]:
            ax.plot([0, 1], values, color=color, lw=2.1, marker=marker, markersize=6, zorder=3)
            ax.annotate(name, (0, values[0]), xytext=(-54, 0), textcoords="offset points",
                        va="center", ha="right", color=color, size=10)
            ax.annotate(f"{values[0]:.3f}", (0, values[0]), xytext=(-8, 0), textcoords="offset points",
                        va="center", ha="right", weight="bold", color=color, size=11)
            ax.annotate(f"{values[1]:.3f}", (1, values[1]), xytext=(9, 0), textcoords="offset points",
                        va="center", weight="bold", color=color, size=11)
        for i, label, align, offset in [(0, "No earnings release", "right", 0), (1, "Earnings release", "left", 0)]:
            ax.annotate(label, (i, .202), ha=align, va="top", size=12, weight="bold")
            ax.annotate(f"{groups.windows.iloc[i]:,} windows", (i, .202), xytext=(offset, -17),
                        textcoords="offset points", ha=align, va="top", size=10, color=DIM)
        # Label each vertical gap next to its end, offset from the two forecast labels.
        for i, x, ha in [(0, .018, "left"), (1, .976, "right")]:
            mid = .5 * (option[i] + hist[i])
            ax.text(x, mid + (.001 if i == 0 else -.001), f"{groups.advantage.iloc[i]:.3f}",
                    size=10.5, color=INK, va="center", ha=ha, fontstyle="italic")
        rule(.337)
        caption(.07, .30, "How much did the advantage change?", family="DejaVu Serif", size=17)
        caption(.07, .258, "Company and entry-month effects · log-loss units", size=9, color=DIM)
        caption(.93, .258, "Estimate  [95% interval]", size=9, ha="right", color=DIM)
        descriptions = {"earnings minus other": "Earnings vs. other windows",
                        "high minus low during earnings": "High vs. low past surprise during earnings",
                        "extra earnings effect for high surprise": "Extra earnings effect for high-surprise firms"}
        bx = fig.add_axes([.495, .107, .215, .122], facecolor=PAPER)
        bx.set(xlim=(-.08,.043), ylim=(-.5, 2.5), yticks=[])
        bx.axvline(0, color=RULE, lw=1.2)
        bx.spines[:].set_visible(False)
        
        bx.set_xticks([-.06,-.03,0,.03], ["−.06","−.03","0","+.03"])
        bx.tick_params(axis="x", labelsize=8, length=0, pad=1, colors=DIM)
        def number(x):
            return f"{x:+.3f}".replace("-", "−")
        for i, (key, description) in enumerate(descriptions.items()):
            row = fits.loc[key]
            y = 2-i
            fy = .107 + (y+.5)*.122/3
            bx.plot([row.lower,row.upper], [y,y], color=INK, lw=1.5, solid_capstyle="butt")
            bx.scatter(row.estimate, y, s=21, color=INK, zorder=3)
            caption(.07, fy, description, size=9.5)
            caption(.93, fy, f"{number(row.estimate)}   [{number(row.lower)}, {number(row.upper)}]",
                    family="DejaVu Sans Mono", size=8.3, ha="right")
        rule(.075)
        all_n = fits.observations.iloc[0]
        full_n = contrasts.loc[contrasts.policy.eq("include boundary"), "observations"].iloc[0]
        caption(.07, .046, f"{all_n:,} windows across {groups.issuers.max()} stocks. {full_n-all_n} releases fell on the entry or expiry date and lacked a time of day.",
                color=DIM, size=9)
        caption(.07, .024, "Provisional earnings calendar and surprise groups from AlphaQuery / Zacks.", color=DIM, size=8)
        fig.savefig(output, dpi=230, facecolor=PAPER)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.directory, args.output)
