"""Рисунки статті. Кожний графік читає лише перевірені вихідні таблиці."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap
from paper_score import read, CTX, DEST

OUT=DEST.parent/"figures"
BLUE,TEAL,RED="#165689","#00796D","#B84720"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
    "axes.spines.right":False,"axes.edgecolor":"black","axes.labelcolor":"black",
    "text.color":"black","xtick.color":"black","ytick.color":"black",
    "legend.frameon":False,"svg.hashsalt":"coverage","svg.fonttype":"path"})
def fmt(x,n=0):
    return f"{x:,.{n}f}".replace(","," ").replace(".",",").replace("-","−")


def base(ax,axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color="#dce2e6",lw=.75)
    ax.tick_params(length=3)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,i:fmt(x,1 if x%1 else 0)))


def export(fig,name):
    OUT.mkdir(exist_ok=True)
    for ext in ("png","svg"):
        fig.savefig(OUT/(name+"."+ext),dpi=600,facecolor="white",
                    bbox_inches="tight",pad_inches=.13,metadata={"Date":None} if ext=="svg" else {})
    path=OUT/(name+".svg")
    path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf8").splitlines())+"\n",encoding="utf8")
    plt.close(fig)


def daily():
    # Обидві панелі мають однаковий знаменник, тому відображаємо кількість.
    df=read("daily_summary")
    fig,axs=plt.subplots(1,2,figsize=(8,3.4),layout="constrained",sharey=True)
    for ax,(plan,g),color in zip(axs,df.groupby("plan"),[BLUE,TEAL]):
        base(ax)
        ax.set_title(f"План {fmt(plan)} т",fontsize=12)
        bars=ax.bar(g.margin,g.misses,color=color,width=.60)
        ax.bar_label(bars,padding=4)
        ax.set(ylim=(0,117),xticks=range(6),xlabel="Запас продуктивності, %")
    axs[0].set_ylabel("Невиконання з 2 400 перевірок")
    export(fig,"01_daily")


def accuracy():
    # Смужки від нуля. Показники в різних одиницях мають власні шкали.
    data=read("accuracy").query("scope=='all'")
    fig,axs=plt.subplots(1,3,figsize=(8.7,3.5),layout="constrained")
    for ax,col,title,n in zip(axs,["tons_mae","hours_mae","cost_mae"],
            ["Мінімум за добу, т","Тривалість, год","Витрати, грн"],[1,3,0]):
        base(ax)
        bars=ax.bar(range(4),data[col],color=[BLUE]*3+[TEAL],width=.66)
        ax.bar_label(bars,labels=[fmt(x,n) for x in data[col]],padding=3,fontsize=9)
        ax.set_xticks(range(4),data.budget)
        ax.set_ylim(0,data[col].max()*1.18)
        ax.set_title(title,fontsize=11,pad=10)
    fig.supxlabel("Частка навчальних сценаріїв, %",fontsize=11)
    axs[0].set_ylabel("Середня абсолютна похибка")
    export(fig,"02_accuracy")


def costs():
    # Точки показують розкид результатів поділів. Відрізки характеризують
    # невизначеність середньої різниці за початкових 30 порівнянь.
    d=read("batch_splits")
    s=read("multiplicity").query("budget<100")
    fig,ax=plt.subplots(figsize=(8,3.7),layout="constrained")
    base(ax,"x")
    ax.axvline(0,color="black",lw=1)
    rng=np.random.default_rng(42)
    for i,r in enumerate(s.itertuples()):
        x=d[d.budget==r.budget].delta
        ax.scatter(x,i+rng.uniform(-.12,.12,len(x)),s=19,color="#8caebe",
                   label="Окремий поділ" if not i else None)
        ax.errorbar(r.delta,i+.24,xerr=[[r.delta-r.lower95],[r.upper95-r.delta]],
                    fmt="D",color=RED,capsize=4,lw=2,label="Середнє та 95 % ДІ" if not i else None)
        ax.text(r.upper95+55,i+.24,"+"+fmt(r.delta),va="center",fontsize=10)
    ax.set_yticks(range(3),["25 %","50 %","75 %"])
    ax.set_ylim(-.42,2.6)
    ax.set_xlim(-125,2250)
    ax.set_xlabel("Різниця витрат між RF та повним прямим відбором, грн на партію")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,i:fmt(x)))
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2)
    export(fig,"03_cost")


def reliability():
    # За навантаження 0 або 5 % жодного порушення не було.
    d=read("conditions")
    assert not d[d[CTX[0]]!=50].failures.any()
    # Рядки й колонки задаємо ключами. Алфавітне сортування методів
    # залежить від регістру і не повинно визначати підписи графіка.
    matrix=d[d[CTX[0]]==50].pivot(index=["method","budget"],columns=CTX[1],values="fail_pct")
    keys=[("RF",i) for i in (25,50,75,100)]+[("direct",100)]
    arr=matrix.reindex(index=keys,columns=[0,5,15,30]).to_numpy()
    agg=read("batch_summary").sort_values("budget")
    assert np.allclose(arr[:4].sum(axis=1)/12,agg.fail_pct)
    assert np.isclose(arr[4].sum()/12,agg.direct_fails.iloc[0]/12)
    fig,ax=plt.subplots(figsize=(7.6,3.8),layout="constrained")
    ax.imshow(arr,cmap=LinearSegmentedColormap.from_list("risk",["#f2f6f8","#f9cd88","#ed8b51"]),
              aspect="auto",vmin=0,vmax=17)
    for (i,j),val in np.ndenumerate(arr):
        ax.text(j,i,fmt(val,2) if val else "0",ha="center",va="center")
    ax.set_yticks(range(5),["RF 25 %","RF 50 %","RF 75 %","RF 100 %","Прямий відбір 100 %"])
    ax.set_xticks(range(4),["0","5","15","30"])
    ax.set_xlabel("Гранична дорожня затримка, %")
    ax.axhline(3.5,color="black",lw=1)
    ax.set_title("Невиконання норми за навантаження вагової 50 %, частка прогонів у %",fontsize=10,pad=12)
    export(fig,"04_reliability")


def generalization():
    # Середні по десяти перевірних прогонах потрібні лише для графіка.
    # У таблиці точності похибки обчислено за кожним прогоном окремо.
    d=read("scatter")
    fig,axs=plt.subplots(1,2,figsize=(8.3,4.4),sharey=True,layout="constrained")
    for ax,name,title,c in zip(axs,["history","uniform"],["Історія для 16 складів техніки","Після доповнення"],[BLUE,TEAL]):
        t=d[d.method==name]
        base(ax,"both")
        ax.scatter(t.minimum_full_day_tons,t.tons,s=7,alpha=.38,color=c,edgecolors="none")
        ax.plot([1000,7000],[1000,7000],ls="--",lw=1.2,color="black")
        ax.set_aspect("equal")
        ax.set(xlim=(1000,7000),ylim=(1000,7000),xticks=[1500,3000,4500,6000])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,i:fmt(x)))
        ax.set_title(title,fontsize=12)
    axs[0].set_ylabel("Прогноз мінімального тоннажу, т")
    fig.supxlabel("Середній мінімальний тоннаж у контрольних прогонах, т",fontsize=11)
    export(fig,"05_coverage")


def laws():
    # Порівнюємо похибки за фіксованого логнормального контролю.
    # Шкала спільна, нуль означає рівність з логнормальним доповненням.
    d=read("history_by_condition").pivot(index=CTX,columns="method",values="ae")
    fig,axs=plt.subplots(1,3,figsize=(8.6,3.7),sharey=True,layout="constrained")
    for ax,load in zip(axs,[0,5,50]):
        base(ax)
        part=d.loc[load]
        ax.axhline(0,color="black",lw=1)
        for name,shift,col,label in [("uniform",-.18,BLUE,"Рівномірний"),("triangular",.18,RED,"Трикутний")]:
            ax.bar(np.arange(4)+shift,part[name]-part.lognormal,width=.34,color=col,label=label)
        ax.set_xticks(range(4),part.index)
        ax.set_title(f"Вагова {load} %",fontsize=11)
    axs[0].set_ylabel("Різниця MAE витрат, грн")
    axs[0].legend(loc="lower left",bbox_to_anchor=(.79,1.11),ncol=2)
    fig.supxlabel("Гранична дорожня затримка, %",fontsize=11)
    export(fig,"06_distributions")


if __name__=="__main__":
    for draw in (daily,accuracy,costs,reliability,generalization,laws):
        draw()
