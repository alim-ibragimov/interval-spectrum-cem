import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open('experiments_raw.json'))
M=[("uniform","Равномерный МК","#8a8a8a"),("vertex","Вершинный МК","#257de0"),("vertex×10","Вершинный МК, бюджет ×10","#00b894"),("cem","CEM + уточнение","#f47230")]
ns=[4,6,8,10]
fig,axs=plt.subplots(1,2,figsize=(10,4.2),dpi=150,sharey=True)
for ax,r in zip(axs,[0.05,0.15]):
    for k,lab,c in M:
        v=[[x[k]['shortfall_%'] for x in R if x['n']==n and x['r']==r] for n in ns]
        ax.fill_between(ns,[min(a) for a in v],[max(a) for a in v],color=c,alpha=.12,lw=0)
        ax.plot(ns,[np.mean(a) for a in v],color=c,lw=2,marker="o",ms=6,label=lab)
    ax.set_title(f"Ширина интервалов r = {int(r*100)}% от |элемента|",fontsize=10,color="#333")
    ax.set_xticks(ns); ax.set_xlabel("Размер матрицы n",color="#333")
    ax.grid(color="#e6e6e6",lw=.6); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Недобор опорной функции, % ширины",color="#333")
axs[0].legend(fontsize=8,frameon=False,loc="upper left")
fig.suptitle("Недобор границы спектрального множества при равном бюджете (~24 000 вычислений)",fontsize=11,color="#333")
fig.tight_layout(); fig.savefig("fig3_experiments.png")
