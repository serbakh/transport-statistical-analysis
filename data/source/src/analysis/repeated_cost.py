"""Повторний відбір складу техніки та незалежна оцінка перевалки партії."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from repeat_daily import ROOT, KEY

OUT = ROOT / "experiments/repeated_cost"
PAIR = ["split", "plan", *KEY[3:]]
REPS = 100


def choose():
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor

    base = pd.read_csv(ROOT / "data/synthetic/scenario_summary.csv")
    assert len(base) == 1836 and not base.duplicated(KEY).any()
    rows = []
    # Змінюємо тільки доступні спостереження. Стан генератора лісу фіксований.
    # Перший поділ повторює попереднє дослідження з бюджетом 75 %.
    for split in range(42, 72):
        train, _ = train_test_split(base, test_size=.25, random_state=split)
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
                best = ranked[ranked.score >= 1.05 * plan].sort_values(KEY).drop_duplicates(KEY[3:])
                assert len(best) == 12
                rows.append(best.assign(split=split, plan=plan, method=method))
    data = pd.concat(rows, ignore_index=True)
    assert len(data) == 1440 and not data.duplicated(PAIR + ["method"]).any()
    ref = pd.read_csv(ROOT / "experiments/method_comparison/choices.csv")
    ref = ref.query("budget == 75 and margin_pct == 5").rename(columns={"target_tons": "plan"})
    assert len(data.query("split == 42").merge(ref, on=KEY + ["method", "plan"])) == 48
    return data


def evaluate(key):
    from src.dissertation_model import Conditions, simulate
    from src.static_contract_study import specification, observation

    n, l, b, scale, road = key
    conditions = Conditions(external_scale_load=scale, road_delay_percent=road)
    rows = []
    # Однакові зерна забезпечують парне порівняння. Параметр добової норми
    # використовується для перевірки результату, рух техніки від нього не залежить.
    for seed in range(81000, 81000 + REPS):
        result = simulate(specification(n, l, b, seed), conditions, daily_min_tons=4000)
        # Функція перевіряє завершення партії та повторно обчислює її вартість.
        row = observation(result, n, l, b)
        rows.append([*key, seed, row["cost_uah"], row["loading_hours"],
                     row["minimum_full_day_tons"], row["first_day_tons"]])
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    data = choose()
    data.to_csv(OUT / "choices.csv", index=False)
    keys = sorted(set(data[KEY].itertuples(index=False, name=None)))
    print(len(keys), "x", REPS, flush=True)
    # Підключаємо код калькуляції без запису результатів у суміжний репозиторій.
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = [row for group in pool.map(evaluate, keys) for row in group]
    raw = pd.DataFrame(rows, columns=KEY + ["seed", "cost", "hours", "minimum", "first"])
    assert len(raw) == REPS * len(keys) and not raw.duplicated(KEY + ["seed"]).any()
    assert not raw.isna().any().any()
    raw.to_csv(OUT / "runs.csv", index=False)


if __name__ == "__main__":
    main()
