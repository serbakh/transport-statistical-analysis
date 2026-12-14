"""Спільне оформлення графіків другого розділу."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
COLORS = ["#184e80", "#008275", "#984b94", "#c24b09"]
# Права межа range не входить до послідовності. На осі будуть значення 4–20.
TRUCKS = range(4, 21)
TRUCK_LABEL = "Кількість самоскидів, од."
TON_LABEL = "Добовий обсяг перевалки, т"
GRID_COLOR = "#dbe2e8"


def configure():
    """Єдині параметри шрифтів, осей, ліній і маркерів для всіх рисунків."""
    # Для друку в градаціях сірого серії відрізняються також маркерами та штрихами.
    # Стале значення svg.hashsalt забезпечує відтворювані ідентифікатори елементів SVG.
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "figure.figsize": (8.6, 4.7), "figure.facecolor": "white",
        "text.color": "black", "axes.labelcolor": "black",
        "axes.labelpad": 7, "axes.edgecolor": "black",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "grid.color": GRID_COLOR, "grid.linewidth": .7,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "xtick.color": "black", "ytick.color": "black",
        "legend.frameon": False, "legend.columnspacing": 1.4,
        "lines.linewidth": 1.85, "lines.markersize": 5,
        "axes.prop_cycle": plt.cycler(color=COLORS, marker=["o", "s", "^", "D"],
                                      linestyle=["-", "--", "-.", ":"]),
        "svg.hashsalt": "transport-digital-twin",
    })


def truck_axes(ax, ylabel, title=None):
    """Спільна горизонтальна шкала та легенда для порівняння розмірів парку."""
    ax.set(xlabel=TRUCK_LABEL, ylabel=ylabel, xticks=list(TRUCKS), xlim=(3.6, 20.4))
    ax.grid(True)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01),
              ncol=len(ax.lines), title=title, fontsize=10)


def save(fig, name):
    """Збереження одного рисунка у растровому та векторному форматах."""
    target = ROOT / "figures" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    # Десяткова кома потрібна й на вкладених осях. На тепловій карті зберігаємо
    # власні підписи рівнів, які вже містять знак відсотка.
    for ax in fig.axes:
        for panel in [ax, *ax.child_axes]:
            if not panel.images:
                panel.yaxis.set_major_formatter(FuncFormatter(
                    lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−")))
    # Для PNG задаємо 600 точок на дюйм. Дату вилучаємо з метаданих,
    # щоб повторний експорт тих самих даних не змінював файл через час запуску.
    for ext in ("png", "svg"):
        fig.savefig(target.with_suffix("." + ext), dpi=600, metadata={"Date": None},
                    bbox_inches="tight", pad_inches=.13)
    plt.close(fig)
