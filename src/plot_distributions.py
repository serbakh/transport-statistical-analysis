"""Графіки надійності та економії для норми 4000 т за добу."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from distribution_sim import OUT


def main():
    data = pd.read_csv(OUT / "summary.csv").query("plan == 4000 and budget < 100")
    # Використовуємо однакові межі осей усередині кожного рядка панелей.
    # Колір відображає розподіл, штрихування відрізняє перенесення від навчання.
    styles = [
        ("uniform", "baseline", "Рівномірний", "black", "-", "o"),
        ("triangular", "transfer", "Трикутний, перенесення", "#156499", "--", "^"),
        ("triangular", "refit", "Трикутний, навчання", "#156499", "-", "o"),
        ("lognormal", "transfer", "Логнормальний, перенесення", "#b9421a", "--", "v"),
        ("lognormal", "refit", "Логнормальний, навчання", "#b9421a", "-", "s")]
    matplotlib.rcParams["svg.hashsalt"] = "distribution"
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey="row", sharex=True)
    for j, budget in enumerate((25, 50, 75)):
        axes[0, j].set_title(f"{budget} % сценаріїв", fontsize=13)
        for row, field in enumerate(("saving", "risk_RF")):
            ax = axes[row, j]
            for law, test, label, color, line, point in styles:
                part = data[(data.budget == budget) & (data.law == law) &
                            (data.experiment == test)].sort_values("margin")
                assert len(part) == 5
                y = part[field] / (1000 if row == 0 else 1)
                ax.plot(part.margin, y, color=color, ls=line, marker=point, lw=1.5,
                        ms=5, label=label, markerfacecolor="white" if line == "--" else color)
            ax.grid(axis="y", color=".86", lw=.6)
            ax.set_xticks([0, 5, 7, 10, 15])
            ax.spines[["top", "right"]].set_visible(False)
            ax.axhline(0, color="black", lw=.65)
        axes[1, j].set_xlabel("Запас продуктивності, %")
    axes[0, 0].set_ylabel("Економія RF, тис. грн на партію")
    axes[1, 0].set_ylabel("Рішення RF з порушеннями із 360")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, .105, 1, 1))
    fig.savefig(OUT / "comparison.png", dpi=600)
    fig.savefig(OUT / "comparison.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
