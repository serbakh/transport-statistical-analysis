"""Рисунки для розділу монографії. Вихідні таблиці залишаються незмінними."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "monograph"
OUT.mkdir(exist_ok=True)
# На аркуші A4 з полями по 2 см максимальна ширина рисунка становить 17 см.
# У SVG шрифт перетворюємо на контури для однакового друку на різних ПК.
FONT = "Times New Roman" if any(f.name == "Times New Roman"
                                for f in font_manager.fontManager.ttflist) else "DejaVu Serif"
plt.rcParams.update({"font.family": FONT, "font.size": 11.5, "axes.edgecolor": "black",
                     "axes.labelcolor": "black", "text.color": "black", "xtick.color": "black",
                     "ytick.color": "black", "svg.fonttype": "path", "svg.hashsalt": "monograph",
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, RED = "#135982", "#ad481d"
BUDGET = [25, 50, 75]
MARGIN = [0, 5, 7, 10, 15]


def fmt(x, digits=0):
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",").replace("-", "−")


def figure(height):
    return plt.subplots(figsize=(17/2.54, height/2.54), layout="constrained")


def save(fig, name):
    # Перевіряємо, що підписи вміщаються у відведену площу без обрізання.
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    assert min(box.x0, box.y0, width-box.x1, height-box.y1) > -.01
    fig.savefig(OUT / (name+".png"), dpi=600)
    fig.savefig(OUT / (name+".svg"), metadata={"Date": None})
    plt.close(fig)


def costs(df):
    # Показуємо обидві абсолютні вартості. Різниця між ними не дає змоги
    # самостійно визначити, який саме спосіб став дорожчим або дешевшим.
    data = df.query("plan == 4000 and margin == 15").set_index("budget").loc[BUDGET+[100]]
    fig, ax = figure(9.5)
    y = np.arange(4)[::-1]
    ax.hlines(y, data.RF/1000, data.direct/1000, color="#8798a0", lw=2)
    for field, title, marker, color, offset in [
            ("direct", "Прямий відбір", "o", BLUE, 11),
            ("RF", "Випадковий ліс (RF)", "D", RED, -12)]:
        x = data[field]/1000
        ax.scatter(x, y, s=50, color=color, marker=marker, label=title, zorder=4)
        for j, (a, b) in enumerate(zip(x, y)):
            if j == 3 and field == "RF":
                continue
            label = fmt(a, 2) if j < 3 else fmt(a, 2)+" (збіг)"
            ax.annotate(label, (a,b), xytext=(0,offset), textcoords="offset points",
                        ha="center", va="center")
    ax.set(yticks=y, yticklabels=[f"{b} %" for b in data.index], ylim=(-.45,3.56),
           xlim=(578.6,585.85), xlabel="Середні витрати на партію, тис. грн",
           ylabel="Частка доступних сценаріїв")
    ax.grid(axis="x", color=".88", lw=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1), ncol=2, frameon=False)
    save(fig, "01_cost")


def variation(df):
    # У кожній парі збігаються поділ і умови. Одне спостереження на рисунку
    # відповідає середній економії за 12 умовами для одного поділу даних.
    source = pd.read_csv(ROOT / "full_batch/by_split.csv")
    x = source.query("plan == 4000 and margin == 15 and budget < 100").pivot(
        index=["budget", "split"], columns="method", values="batch")
    fig, ax = figure(10)
    for i, b in enumerate(BUDGET):
        diff = (x.direct-x.RF).loc[b].to_numpy()/1000
        expected = df.query("budget == @b and plan == 4000 and margin == 15").saving.item()
        assert len(diff) == 30 and abs(diff.mean()*1000-expected)<.00001
        ax.boxplot(diff, positions=[i], widths=.5, showfliers=False, patch_artist=True,
                   boxprops={"facecolor":"#e1edf4"}, medianprops={"color":"black", "lw":1.8})
        # Розносимо точки по горизонталі, зберігаючи точні значення економії.
        jitter = np.random.default_rng(42).uniform(-.18, .18, len(diff))
        ax.scatter(i+jitter, diff, color=BLUE, s=13, alpha=.80, zorder=3)
        ax.scatter(i, diff.mean(), marker="D", color=RED, edgecolor="white", s=53, zorder=4)
    ax.set_xticks(range(3), [f"{b} %" for b in BUDGET])
    ax.set(xlabel="Частка доступних сценаріїв", ylabel="Економія RF, тис. грн на партію",
           ylim=(-.45,10.35))
    ax.grid(axis="y", color=".88", lw=.6)
    ax.legend(handles=[Line2D([],[], marker="o", ls="", color=BLUE, label="Поділ вибірки"),
                       Line2D([],[], marker="D", ls="", color=RED, label="Середнє"),
                       Line2D([],[], color="black", lw=2, label="Медіана")],
              loc="lower center", bbox_to_anchor=(.5,1), ncol=3, frameon=False)
    save(fig, "02_splits")


def intervals(df):
    # Беремо одночасні межі саме з початкової серії 80 порівнянь.
    # Спостереження за повної сітки не мають повторних поділів.
    values = pd.read_csv(ROOT / "inference/cost.csv")
    values = values.query("margin == 15 and contrast == 'direct_minus_RF'")
    assert len(values) == 6
    fig, ax = figure(10)
    ax.axvline(0, color="black", ls="--", lw=1)
    labels = []
    for j,b in enumerate(BUDGET):
        for k,(q,c,m) in enumerate([(3000,BLUE,"o"),(4000,RED,"D")]):
            r = values.query("plan == @q and budget == @b").iloc[0]
            assert abs(r.mean_uah-df.query("budget == @b and margin == 15 and plan == @q").saving.item())<.001
            y = 2*j+k*.67
            lo, mid, hi = r.lower_sim95, r.mean_uah, r.upper_sim95
            ax.errorbar(mid, y, xerr=[[mid-lo],[hi-mid]], fmt=m, color=c, capsize=4, lw=1.6)
            ax.text(hi+130, y, fmt(mid, 1), va="center")
            labels.append(f"{b} %     {fmt(q)} т")
        if j < 2:
            ax.axhline(2*j+1.33, color=".85", lw=.7)
    ax.set_yticks([0,.67,2,2.67,4,4.67], labels)
    ax.set(xlim=(-650,8100), ylim=(5.2,-.5), xlabel="Середня економія RF, грн на партію")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: fmt(x)))
    ax.set_title("Одночасні 95 % довірчі інтервали", fontsize=12, pad=8)
    save(fig, "03_intervals")


def matrix(ax, numbers, labels, columns, color, limit, secondary=None):
    # Числа в клітинках дають змогу читати матрицю у чорно-білому друці.
    # В усіх рядках однаковий знаменник (360 рішень).
    ax.imshow(numbers, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "shade", ["#f7fafb",color]), vmin=0, vmax=limit, aspect="auto")
    for (i,j), value in np.ndenumerate(numbers):
        label = str(int(value))
        if secondary is not None:
            label += f" ({fmt(secondary[i,j])})"
        ax.text(j,i,label, ha="center", va="center", fontsize=12, color="black")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(np.arange(.5,len(columns)-.5), minor=True)
    ax.set_yticks(np.arange(.5,len(labels)-.5), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def reliability(df):
    fig, axes = plt.subplots(2, 1, figsize=(17/2.54, 11/2.54), layout="constrained")
    for ax,field,title in zip(axes, ["risk_direct","risk_RF"],["Прямий відбір","Випадковий ліс (RF)"]):
        table = df.query("plan == 4000 and budget < 100").pivot(
            index="budget",columns="margin",values=field).loc[BUDGET,MARGIN]
        matrix(ax,table.to_numpy(),[f"{b} %" for b in BUDGET],[f"{s} %" for s in MARGIN],"#78b3d0",28)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    fig.supylabel("Частка доступних сценаріїв", fontsize=11.5)
    axes[-1].set_xlabel("Запас продуктивності")
    save(fig, "04_reliability")


def distributions():
    # Без запасу зміни складу найпомітніші. Не змішуємо перенесення
    # рекомендацій з вибором після повторного навчання за новим законом.
    data = pd.read_csv(ROOT / "distributions/summary.csv").query(
        "plan == 4000 and margin == 0 and budget < 100")
    assert len(data) == 15 and data.decisions.eq(360).all()
    order = [("uniform","baseline"), ("triangular","transfer"), ("triangular","refit"),
             ("lognormal","transfer"), ("lognormal","refit")]
    table = data.pivot(index=["law","experiment"],columns="budget",values="risk_RF").loc[order,BUDGET]
    # У дужках зберігаємо кількість невдалих прогонів з урахуванням частоти
    # вибору складу. За однакової кількості рішень вона може відрізнятися.
    misses = data.pivot(index=["law","experiment"], columns="budget", values="misses_RF").loc[order,BUDGET]
    fig, ax = figure(9)
    ax.set_title("Рішення з порушеннями (кількість невдалих прогонів)", fontsize=11, pad=8)
    matrix(ax, table.to_numpy(), ["Рівномірний · базовий", "Трикутний · перенесення",
           "Трикутний · навчання", "Логнормальний · перенесення",
           "Логнормальний · навчання"], [f"{b} %" for b in BUDGET], "#e8a571", 28, misses.to_numpy())
    ax.set_xlabel("Частка доступних сценаріїв")
    save(fig, "05_distributions")


def cost_risk():
    """Зіставляємо витрати й надійність за однакової добової норми."""
    data = pd.read_csv(ROOT / "full_batch/summary.csv")
    # Беремо лише економічний відбір RF для всієї партії. У стовпці
    # daily наведено інший спосіб відбору, який тут не порівнюємо.
    data = data.query("plan == 4000 and method == 'RF'")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(17/2.54, 14/2.54),
                             layout="constrained")
    styles = [(BLUE, "o", "-"), (RED, "s", "--"),
              ("#207455", "^", "-."), ("#553875", "D", ":")]
    for budget, (color, marker, line) in zip([25, 50, 75, 100], styles):
        rows = data[data.budget == budget].set_index("margin").sort_index()
        assert rows.index.tolist() == MARGIN
        # Повна таблиця дає 12 рекомендацій, неповні вибірки дають
        # 30 поділів по 12 рекомендацій. У чисельнику рахуємо рішення,
        # для яких хоча б один зі 100 прогонів виявив порушення норми.
        assert rows.n.eq(12 if budget == 100 else 360).all()
        risk = 100 * rows.risk_batch / rows.n
        for ax, y in zip(axes, [rows.batch / 1000, risk]):
            ax.plot(rows.index, y, color=color, ls=line, marker=marker,
                    ms=5, lw=1.6, label=f"{budget} %")
    for ax, title in zip(axes, ["Середні витрати на партію, тис. грн",
                                "Частка рішень із порушенням добової норми, %"]):
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#d8d8d8", lw=.6)
        ax.set_axisbelow(True)
        ax.set_xticks(MARGIN)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(
            lambda x, _: f"{x:g}".replace(".", ",")))
    axes[0].legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.14),
                   frameon=False, title="Частка доступних сценаріїв")
    axes[1].set_xlabel("Запас продуктивності, %")
    axes[1].set_ylim(-.5, 9)
    save(fig, "06_cost_risk")


if __name__ == "__main__":
    base = pd.read_csv(ROOT / "full_batch/within_batch.csv")
    assert len(base) == 40 and not base.duplicated(["plan","budget","margin"]).any()
    assert base.loc[base.budget < 100,"n"].eq(360).all()
    costs(base)
    variation(base)
    intervals(base)
    reliability(base)
    distributions()
    cost_risk()
