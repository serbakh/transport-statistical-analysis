"""Порівняння вкладених вибірок за однакового набору контрольних зерен."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from repeated_cost import OUT as BASE, KEY, REPS, evaluate

PRIOR = BASE.parent / "budget_cost"
OUT = BASE.parent / "margin_cost"
PAIR = ["margin", "budget", "split", "plan", *KEY[3:]]
from repeat_daily import ROOT


def choose(budget):
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor

    base = pd.read_csv(ROOT / "data/synthetic/scenario_summary.csv")
    assert len(base) == 1836 and not base.duplicated(KEY).any()
    rows = []
    # Змінюємо тільки доступні спостереження. Стан генератора лісу фіксований.
    for split in range(42, 72):
        train, _ = train_test_split(base, test_size=1-budget/100, random_state=split)
        assert len(train) == len(base)*budget//100
        model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=3)
        model.fit(train[KEY], train.total_tons)
        model.n_jobs = 1
        for method, pool, score in [
            ("direct", train, train.total_tons),
            ("RF", base, model.predict(base[KEY])),
        ]:
            # В обох процедурах мінімізуємо послідовно кількість самоскидів,
            # механізмів навантаження та точок розвантаження. Тарифи тут не задіяні.
            ranked = pool[KEY].assign(score=score, unseen=~pool.index.isin(train.index))
            for plan in (3000, 4000):
                # Поріг впливає лише на відбір. Відсутність допустимого складу
                # зберігаємо окремо від випадків порушення норми під час перевалки.
                for margin in (5, 7, 10, 15):
                    threshold = plan * (100 + margin) / 100
                    best = ranked[ranked.score >= threshold].sort_values(KEY).drop_duplicates(KEY[3:])
                    grid = base[KEY[3:]].drop_duplicates().merge(best, on=KEY[3:], how="left")
                    rows.append(grid.assign(split=split, plan=plan, method=method, margin=margin))
    data = pd.concat(rows, ignore_index=True)
    data["budget"] = budget
    assert len(data) == 5760 and not data.duplicated(PAIR + ["method"]).any()
    return data


def main():
    OUT.mkdir(exist_ok=True)
    # За того самого генератора train_test_split бере останні рядки однієї
    # перестановки. Отже, 459 рядків входять до 918, а ті до 1377.
    data = pd.concat([choose(25), choose(50)])
    data.to_csv(OUT / "choices.csv", index=False)
    old = pd.concat([pd.read_csv(BASE / "runs.csv"), pd.read_csv(PRIOR / "additional_runs.csv")])
    # Повторно використовуємо контрольні результати для ідентичних сценаріїв.
    def keys(table):
        return set(table[KEY].dropna().astype(int).itertuples(index=False, name=None))

    new = sorted(keys(data) - keys(old))
    print(len(new), "x", REPS, flush=True)
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = [row for group in pool.map(evaluate, new) for row in group]
    raw = pd.DataFrame(rows, columns=old.columns)
    assert len(raw) == REPS * len(new) and not raw.duplicated(KEY + ["seed"]).any()
    assert not raw.isna().any().any()
    raw.to_csv(OUT / "additional_runs.csv", index=False)


if __name__ == "__main__":
    main()
