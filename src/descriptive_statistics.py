"""Описова статистика перевалки партії 10 000 т за двома способами відбору."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/source/experiments"
OUT = ROOT / "results/descriptive"
CONDITIONS = ["external_scale_load", "road_delay_percent"]
KEY = ["number_of_trucks", "number_of_loaders", "unload_points", *CONDITIONS]
GROUP = ["budget", "margin", "plan"]
SPLIT = [*GROUP, "split"]


def read_inputs():
    """Перевіряємо копії та відокремлюємо контрольні прогони від рішень."""
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Змінився вихідний файл {path}")

    # Кожна наступна серія містить тільки нові прогони. Добове моделювання
    # має інший горизонт часу, тому його результати сюди не включаємо.
    runs = pd.concat([pd.read_csv(SRC / path) for path in (
        "repeated_cost/runs.csv", "budget_cost/additional_runs.csv",
        "margin_cost/additional_runs.csv")], ignore_index=True)
    assert len(runs) == 38200 and not runs.isna().any().any()
    assert not runs.duplicated(KEY + ["seed"]).any()
    assert runs.seed.between(81000, 81099).all()
    assert runs.groupby(KEY).size().eq(100).all()

    # Таблиця margin_cost вже охоплює 25 і 50 % за запасу 5 %.
    # Додаємо лише 75 %, інакше частина рішень потрапить у розрахунок двічі.
    def combine(name):
        margins = pd.read_csv(SRC / "margin_cost" / name)
        budgets = pd.read_csv(SRC / "budget_cost" / name)
        extra = budgets[budgets.budget == 75].assign(margin=5)
        return pd.concat([margins, extra], ignore_index=True)

    choices = combine("choices.csv")
    assert len(choices) == 12960 and not choices.isna().any().any()
    assert not choices.duplicated(SPLIT + CONDITIONS + ["method"]).any()
    assert choices.groupby(SPLIT + ["method"]).size().eq(12).all()
    return runs, choices, combine("by_split.csv")


def describe(frame, keys, metrics):
    """Один рядок результату відповідає одній групі та одному показнику."""
    tables = []
    for metric in metrics:
        g = frame.groupby(keys)[metric]
        # std у pandas за замовчуванням використовує дільник n-1.
        stats = g.agg(n="size", mean="mean", sd="std", minimum="min",
                      median="median", maximum="max")
        for p in (5, 25, 75, 95):
            stats[f"p{p}"] = g.quantile(p / 100, interpolation="linear")
        stats["iqr"] = stats.p75 - stats.p25
        # Економія може змінювати знак, а кількість порушень часто нульова.
        # Для них відносне стандартне відхилення не інтерпретуємо.
        stats["cv_pct"] = (100 * stats.sd / stats["mean"]
                           if metric in {"cost", "hours", "minimum_tons"} else np.nan)
        tables.append(stats.assign(metric=metric).reset_index())
    return pd.concat(tables, ignore_index=True)


def save(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6f")


def main():
    runs, choices, reference = read_inputs()
    # Перший рівень. Для фіксованого складу й умов змінюються лише випадкові
    # тривалості та інші параметри прогону. Норма на вибір складу впливає,
    # проте на саму симуляцію вже вибраної конфігурації не впливає.
    runs = runs.rename(columns={"minimum": "minimum_tons"})
    physical = describe(runs, KEY, ["cost", "hours", "minimum_tons"])

    # Другий рівень. Кожному рішенню ставимо у відповідність 100 прогонів.
    # Повторне використання результату не створює нового незалежного прогону.
    joined = choices.merge(runs, on=KEY)
    assert len(joined) == len(choices) * 100
    joined["fail"] = joined.minimum_tons < joined.plan
    cases = joined.groupby(SPLIT + CONDITIONS + ["method"]).agg(
        cost=("cost", "mean"), hours=("hours", "mean"), failures=("fail", "sum"))
    cases = cases.reset_index()
    cases["risk"] = cases.failures > 0

    # Третій рівень. За кожного поділу однаково зважуємо 12 зовнішніх умов.
    # Обидва плани розглядаємо окремо, щоб не змішувати різні норми.
    split = cases.groupby(SPLIT + ["method"]).agg(
        cost=("cost", "mean"), hours=("hours", "mean"),
        failures=("failures", "sum"), risk=("risk", "sum")).reset_index()
    assert split.groupby(GROUP + ["method"]).size().eq(30).all()
    # Контроль розрахунків за первинними підсумками, округленими до 6 знаків.
    for method in ["RF", "direct"]:
        check = split[split.method == method].merge(reference, on=SPLIT, validate="1:1")
        assert len(check) == len(reference) == 540
        for field in ["cost", "hours", "failures", "risk"]:
            col = method if field == "cost" else f"{field}_{method}"
            np.testing.assert_allclose(check[field], check[col], atol=0.000001, rtol=0)

    # Різницю обчислюємо для пар одного поділу до розрахунку квантилів.
    # Додатний знак відповідає меншим витратам за рекомендацією RF.
    paired = split.pivot(index=SPLIT, columns="method", values="cost").reset_index()
    paired["saving"] = paired.direct - paired.RF
    OUT.mkdir(parents=True, exist_ok=True)
    save(physical, "within_configuration")
    save(split, "split_values")
    save(describe(split, GROUP + ["method"], ["cost", "hours", "failures", "risk"]),
         "between_splits")
    save(describe(paired, GROUP, ["saving"]), "savings")
    save(describe(cases, GROUP + ["method"], ["cost", "hours"]), "between_decisions")
    print("Перевірено 38 200 прогонів та 1 080 підсумків за поділами.")


if __name__ == "__main__":
    main()
