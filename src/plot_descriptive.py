"""Розподіл різниці витрат між 30 поділами за запасу 5 %."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from descriptive_statistics import OUT


def main():
    # Порівнюємо частки даних за спільного запасу, доступного для всіх серій.
    data = pd.read_csv(OUT / "split_values.csv")
    pairs = data[data.margin == 5].pivot(
        index=["plan", "budget", "split"], columns="method", values="cost")
    effect = (pairs.direct - pairs.RF) / 1000
    matplotlib.rcParams["svg.hashsalt"] = "descriptive"
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, layout="constrained")
    for ax, plan in zip(axes, (3000, 4000)):
        ax.set_title(f"Добова норма {plan} т", fontsize=13, pad=10)
        ax.axhline(0, color="black", lw=1, ls="--")
        for i, budget in enumerate((25, 50, 75)):
            y = effect.loc[plan, budget].to_numpy()
            # Усі точки показано окремо, тому повторні позначки викидів вимкнені.
            ax.boxplot(y, positions=[i], widths=.56, showfliers=False,
                       patch_artist=True, boxprops={"facecolor": "#dceaf2"},
                       medianprops={"color": "black", "linewidth": 2})
            # Горизонтальне зміщення розділяє точки, воно не кодує значення.
            x = np.random.default_rng(42).uniform(-.2, .2, len(y))
            ax.scatter(i + x, y, s=16, color="#145b75", alpha=.72, zorder=3)
            ax.scatter(i, y.mean(), marker="D", s=48, facecolor="#e69032",
                       edgecolor="black", linewidth=.8, zorder=4)
        ax.set_xticks(range(3), ["25 %", "50 %", "75 %"])
        ax.set_xlabel("Частка доступних сценаріїв")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dddddd", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Витрати прямого відбору мінус витрати RF, тис. грн")
    fig.supxlabel("Точка — один поділ вибірки     |     Ромб — середнє     |     Риска в прямокутнику — медіана",
                  fontsize=10)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"savings_5pct.{ext}", dpi=600, metadata={"Date": None} if ext == "svg" else {})
    plt.close(fig)


if __name__ == "__main__":
    main()
