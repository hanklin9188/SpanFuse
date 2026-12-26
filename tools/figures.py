"""Regenerate README figures from the included evidence, without a GPU."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parents[1]
out = root / "figures"
out.mkdir(exist_ok=True)
ink, teal, blue, orange = "#162d49", "#00796e", "#375dba", "#ba5520"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink,
                     "ytick.color": ink, "font.size": 12, "svg.hashsalt": "paper"})

def rows(name):
    with (root / "evidence" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))

def architecture(stages):
    fig, ax = plt.subplots(figsize=(13, 2.05))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 13), ylim=(0, 2.05))
    ax.axis("off")
    for i, (title, a, b) in enumerate(stages):
        x = .12 + i * 3.29
        color = [blue, teal, teal, orange][i]
        ax.add_patch(FancyBboxPatch((x,.13), 2.86, 1.78, boxstyle="round,pad=0.02,rounding_size=.12",
                                    fc=color+"0D", ec=color+"70"))
        for y, label, size, c in [(1.60, f"0{i+1}",10,color),(1.21,title,14,ink),(.75,a,12,ink),(.40,b,12,ink)]:
            ax.text(x+.16,y,label,fontsize=size,color=c,weight="bold" if y>1 else "normal",va="center")
        if i < 3:
            ax.annotate("", (x+3.28,1), (x+2.87,1), arrowprops=dict(arrowstyle="->",color=ink,lw=1.6))
    fig.savefig(out/"architecture.svg",metadata={"Date":None})
    plt.close(fig)

def panel(ax, title, axis="y"):
    ax.set_title(title, loc="left", pad=16, weight="bold", fontsize=15)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.grid(axis=axis,color="#dfe6ef")
    ax.set_axisbelow(True)

def save(fig):
    fig.savefig(out/"results.png", dpi=180, bbox_inches="tight", pad_inches=.3)

architecture([("Pair documents", "Counterfactual edits", "Same question"),
              ("Encode segments", "128-token segments", "Learned soft slots"),
              ("Allocate budget", "Estimate quality loss", "Dynamic programming"),
              ("Frozen reader", "Paired correctness", "Reuse and latency")])
fig,(a,b)=plt.subplots(1,2,figsize=(12,3.8),gridspec_kw={"wspace":.44})
for ax,domain,title in [(a,"P1","A    Document controls  /  80 groups"),(b,"dev","B    Early baselines  /  40 groups")]:
    panel(ax,title,"x")
    sub=[r for r in rows("summary") if r["seed"]=="17" and r["domain"]==domain and
         (r["method"] in ("Empty","Wrong document","Head+tail") if domain=="P1" else r["method"] in ("Pooling","Warmup"))]
    labels=[]
    ax.axvline(0,color=ink,ls="--",lw=1.2)
    for i,r in enumerate(sub[::-1]):
        labels.append(r["method"]+(" "+r["ratio"]+"×" if r["ratio"]!="1" else ""))
        v,lo,hi=[float(r[k]) for k in ("delta_pp","ci_low","ci_high")]
        ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt="o",color=blue if ax==a else teal,ms=8,lw=2,capsize=5)
    ax.set(yticks=range(len(labels)),yticklabels=labels,ylim=(-.5,3.5),xlabel="Pair accuracy vs. full document (pp)")
save(fig)
