"""Export descriptive plots and selected, prespecified test examples."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

TEAL = "#006C68"
INK = "#182D42"
GOLD = "#B46C25"


def summarize(folder):
    pred = pd.read_json(folder / "predictions.jsonl",lines=True)
    pred["m5_residual"] = pred.M5-pred.actual
    pred["gain"] = (pred.M1-pred.actual).abs() - pred.m5_residual.abs()
    cases = []
    chosen = set()
    for label, field, ascending in [
        ("Largest overestimate","m5_residual",False), ("Largest underestimate","m5_residual",True),
        ("Largest improvement with art","gain",False), ("Largest setback with art","gain",True)]:
        remaining = pred.loc[~pred.app_id.isin(chosen)]
        pick = remaining.sort_values([field,"app_id"],ascending=[ascending,True]).iloc[0].to_dict()
        chosen.add(pick["app_id"])
        cases.append(dict(selection=label,**pick))
    return pred,pd.DataFrame(cases)


def figures(root, results, out):
    out.mkdir(parents=True,exist_ok=True)
    folder = results / "split_1000_s4908"
    pred,cases = summarize(folder)
    cases.to_json(out/"examples.jsonl",orient="records",lines=True,force_ascii=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "font.size":10, "text.color":INK,"axes.labelcolor":INK,
                         "xtick.color":INK,"ytick.color":INK})
    fig,(left,right) = plt.subplots(1,2,figsize=(10,3.65),layout="constrained")
    for ax,model,title in [(left,"M1","Metadata only"),(right,"M5","Metadata and cover")]:
        ax.hexbin(pred.actual,pred[model],extent=(0,100,0,100),gridsize=24,cmap="GnBu",
                  mincnt=1,bins="log",linewidths=.22,edgecolors="#9bb6be")
        ax.plot([0,100],[0,100],color=GOLD,lw=1.4,ls="--",label="Exact prediction")
        ax.set(xlim=(0,100),ylim=(0,100),xlabel="Observed positive reviews (%)",ylabel="Predicted (%)",title=title)
        ax.set_xticks([0,25,50,75,100])
        ax.set_yticks([0,25,50,75,100])
        ax.set_aspect("equal")
        ax.legend(frameon=False,loc="lower right",fontsize=8)
    fig.savefig(out/"predictions.png",dpi=175,bbox_inches="tight")
    plt.close(fig)
    metrics = pd.read_csv(folder/"metrics.csv").set_index("model")
    order = ["B0","M1","M2","M3","M4","M5"]
    fig,ax = plt.subplots(figsize=(7.3,3.2),layout="constrained")
    names=["Mean","Metadata","Cover","Cover + developer","Cover + genre & price","Cover + all metadata"]
    vals=metrics.loc[order,"mae"].to_numpy()
    ax.barh(names,vals,color=[TEAL if n=="M5" else "#94ABBA" for n in order],height=.6)
    ax.invert_yaxis()
    ax.set_xlabel("Test MAE (percentage points)")
    ax.set_xlim(0,vals.max()*1.16)
    for i,v in enumerate(vals):
        ax.text(v+.10,i,f"{v:.2f}",va="center",fontsize=10)
    fig.savefig(out/"ablation.png",dpi=175,bbox_inches="tight")
    plt.close(fig)
    for row in cases.itertuples():
        src=root/"images"/f"{row.app_id}.jpg"
        dest=out/f"header_{row.app_id}.jpg"
        if src.exists():
            dest.write_bytes(src.read_bytes())
    return pred,cases


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("figures"))
    a=p.parse_args()
    figures(a.data,a.results,a.out)

