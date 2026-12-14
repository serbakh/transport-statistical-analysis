"""Варіація добових результатів і частота невиконання плану за різних рівнів запасу."""
import numpy as np
import pandas as pd
from plot_style import configure, plt, save, COLORS
from repeat_daily import OUT, REPS, KEY, GROUP


def summarize():
    """Розрахунок показників за сценарієм, управлінським рішенням та рівнем запасу."""
    runs = pd.read_csv(OUT / "runs.csv")
    choices = pd.read_csv(OUT / "choices.csv")
    # Кожна з 2 × 6 × 12 постановок повинна мати одне рішення.
    # Початкові значення генератора в таблиці прогонів не повторюються.
    assert runs.seed.is_unique and len(choices) == 144
    assert not choices.duplicated([*GROUP, "margin_pct"]).any()
    stats = []
    # Групуємо за всіма п’ятьма параметрами. Так вимірюємо випадкові коливання
    # за фіксованих умов, без домішки відмінностей між конфігураціями.
    for key, sample in runs.groupby(KEY):
        assert len(sample) == REPS
        row = dict(zip(KEY, key))
        # У межах групи маємо 200 добових значень кожного показника.
        # Тривалість доставки й очікування вже усереднено за завершеними рейсами
        # кожної доби. У подальшому порівнянні кожна доба має однакову вагу.
        for field in ("total_tons", "total_trips", "average_cycle_time", "avg_wait_unload"):
            values = sample[field].to_numpy()
            mean = values.mean()
            # За нульового середнього відносну варіацію визначити неможливо.
            # У досліджуваних сценаріях середні значення всіх показників додатні.
            assert mean > 0
            row[field + "_mean"] = mean
            # Лінійний коефіцієнт використовує середнє абсолютне відхилення від середнього.
            # Квадратичний використовує стандартне відхилення з дільником N (ddof=0).
            # Обидві величини нормуємо на середнє і переводимо у відсотки.
            row[field + "_linear_pct"] = 100 * np.abs(values - mean).mean() / mean
            row[field + "_quadratic_pct"] = 100 * values.std(ddof=0) / mean
        stats.append(row)
    pd.DataFrame(stats).to_csv(OUT / "variation.csv", index=False, float_format="%.6f")
    # До кожного рішення приєднуємо його 200 прогонів. Якщо різні пороги
    # вибрали однакові ресурси за тих самих умов, відповідні рядки повторяться.
    # Кількість рядків після з’єднання не є кількістю незалежних симуляцій.
    paired = choices.merge(runs, on=KEY)
    assert len(paired) == len(choices) * REPS
    # Для перевірки беремо план без запасу. Наприклад, 4050 т виконують план
    # 4000 т навіть за порога відбору 4200 т. Перевищення плану дає нульовий дефіцит.
    paired["shortfall"] = (paired.target_tons - paired.total_tons).clip(lower=0)
    paired["miss"] = paired.shortfall > 0
    # Окремо для кожного рішення рахуємо кількість невиконань і межі тоннажу.
    # Середній дефіцит охоплює всі прогони, включно з днями без дефіциту.
    detail = paired.groupby(list(choices.columns)).agg(
        trials=("seed", "size"), misses=("miss", "sum"), mean_tons=("total_tons", "mean"),
        min_tons=("total_tons", "min"), max_tons=("total_tons", "max"),
        mean_shortfall_t=("shortfall", "mean")).reset_index()
    detail["miss_pct"] = 100 * detail.misses / detail.trials
    detail.to_csv(OUT / "by_condition.csv", index=False, float_format="%.6f")
    # Усі 12 поєднань умов мають однакову вагу. Середня кількість самоскидів
    # характеризує набір рішень і може бути дробовою. Для кожної окремої доби
    # кількість техніки ціла. Зберігаємо також найбільшу частоту невиконання
    # серед окремих поєднань умов, щоб загальне середнє не приховало проблемний випадок.
    report = detail.groupby(["target_tons", "margin_pct"]).agg(
        conditions=("trials", "size"), evaluations=("trials", "sum"), misses=("misses", "sum"),
        worst_condition_pct=("miss_pct", "max"), mean_trucks=("number_of_trucks", "mean"),
        mean_loaders=("number_of_loaders", "mean"), mean_unload_points=("unload_points", "mean"),
        mean_shortfall_t=("mean_shortfall_t", "mean")).reset_index()
    assert report.conditions.eq(12).all()
    # Знаменник дорівнює 12 × 200. Нуль невиконань у цих спостереженнях
    # не гарантує виконання плану в наступному прогоні.
    report["miss_pct"] = 100 * report.misses / report.evaluations
    report.to_csv(OUT / "summary.csv", index=False, float_format="%.6f")
    return report


def chart(report):
    """Зіставлення частоти невиконання плану та потреби в самоскидах."""
    configure()
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.0))
    fig.subplots_adjust(hspace=.55)
    # На обох панелях однаковий колір відповідає одному добовому плану.
    # Невеликий зсув по горизонталі розділяє два стовпчики одного рівня запасу.
    for i, (target, part) in enumerate(report.groupby("target_tons")):
        for j, field in enumerate(("miss_pct", "mean_trucks")):
            ax = axes[j]
            bars = ax.bar(part.margin_pct + (i - .5)*.39, part[field], width=.37,
                          color=COLORS[i], label=f"План {target} т")
            labels = [f"{x:.2f}".replace(".", ",") if x else "0" for x in part[field]]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=10)
    for ax, title, top in zip(axes, ("Частота невиконання добового плану, %",
                                     "Середня кількість самоскидів за 12 поєднань умов, од."), (11, 12)):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=8)
        ax.set(xticks=range(6), ylim=(0, top), xlabel="Прогнозний запас, %")
        ax.grid(axis="y")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(.5, 1.035))
    save(fig, "daily_reserve")


if __name__ == "__main__":
    chart(summarize())
