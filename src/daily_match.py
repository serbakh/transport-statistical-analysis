"""Відтворення добового відбору для всіх спільних порогів, зокрема 0 %."""
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from check_batch import KEY, OUT, SRC


def main():
    base = pd.read_csv(Path(sys.argv[1]) / "data/synthetic/scenario_summary.csv")
    rows = []
    for budget, split in [(100, 0)] + [(b, s) for s in range(42, 72) for b in (25, 50, 75)]:
        # Рядки мають той самий порядок, що й у попередньому добовому експерименті.
        train = base if budget == 100 else train_test_split(
            base, test_size=1-budget/100, random_state=split)[0]
        model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=3)
        model.fit(train[KEY], train.total_tons)
        model.n_jobs = 1
        for method, pool in [("RF", base[KEY].assign(tons=model.predict(base[KEY]))),
                             ("direct", train[KEY].assign(tons=train.total_tons))]:
            ranked = pool.sort_values(KEY)
            for plan in (3000, 4000):
                for margin in (0, 5, 7, 10, 15):
                    # Послідовність у KEY задає пріоритет мінімізації ресурсів.
                    best = ranked[ranked.tons >= plan*(100+margin)/100].drop_duplicates(KEY[3:])
                    assert len(best) == 12
                    rows.append(best.assign(budget=budget, split=split, plan=plan,
                                            margin=margin, method=method))
    daily = pd.concat(rows, ignore_index=True)
    # Незалежно перевіряємо всі раніше оприлюднені добові рішення.
    ref = pd.concat([pd.read_csv(SRC / "margin_cost/choices.csv"),
                     pd.read_csv(SRC / "budget_cost/choices.csv").query("budget == 75").assign(margin=5)])
    fields = KEY + ["budget", "split", "plan", "margin", "method"]
    assert len(ref.merge(daily, on=fields, validate="1:1")) == len(ref) == 12960
    daily.to_csv(OUT / "daily.csv", index=False)


if __name__ == "__main__":
    main()
