"""Render the earnings comparison figures from aggregate outputs."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK="#142F40"
TEAL="#056F70"
RUST="#A6502B"
MUTE="#586B75"
RULE="#CBD7D8"


def draw(apple, dest):
    dest.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":10,
                         "text.color":INK,"axes.labelcolor":MUTE,"xtick.color":MUTE})
    fig,ax=plt.subplots(figsize=(8.2,2.6))
    fig.subplots_adjust(left=.25,right=.93,bottom=.22,top=.89)
    vals=[apple["actual_rms_pct"],apple["close_to_close_rms_pct"],apple["lower_rms_pct"],apple["mid_rms_pct"]]
    names=["Observed overnight", "Observed close-to-close", "Options · lower spread", "Options · midpoint"]
    for i,(v,name,color) in enumerate(zip(vals,names,[MUTE,INK,RUST,TEAL])):
        y=3-i
        ax.hlines(y,0,v,color=color,linewidth=3.7)
        ax.scatter(v,y,s=56,color=color,zorder=3)
        ax.text(-.12,y,name,ha="right",va="center",size=10,color=color)
        ax.text(v+.11,y,f"{v:.2f}%",ha="left",va="center",size=12,color=color,weight="bold")
    ax.set(xlim=(0,5.12),ylim=(-.5,3.55),yticks=[],xticks=[0,1,2,3,4,5],xlabel="Root-mean-square move (%)")
    ax.grid(axis="x",color=RULE,lw=.6); ax.set_axisbelow(True)
    ax.tick_params(length=0); ax.spines[:].set_visible(False)
    fig.savefig(dest/"apple_earnings_rms.pdf");plt.close(fig)


if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apple",type=Path,default=root/"reported/apple_earnings.json")
    p.add_argument("--out",type=Path,default=Path("figures"))
    args=p.parse_args()
    draw(json.loads(args.apple.read_text()),args.out)
