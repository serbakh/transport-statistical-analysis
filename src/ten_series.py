"""Відбір за десятьма серіями та повторне відтворення архівного відбору."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from check_batch import SRC, ROOT, OUT, KEY
from compare_batch import PAIR

NEW = ROOT / "results/daily_ten"


def prepare():
    global base, runs
    base = pd.read_csv(SRC.parent / "data/synthetic/scenario_summary.csv")
    data = pd.read_csv(SRC / "daily_series/runs.csv")
    # П'ять контрольних серій не потрапляють до навчання чи прямого відбору.
    runs = data[data.seed.between(1000, 1009)]
    assert len(runs) == 18360 and not runs.duplicated(KEY + ["seed"]).any()


def choose(item):
    budget, split = item
    # Індекси ділимо до приєднання повторів, як у daily_match.py.
    # Для нового лісу зберігаємо порядок серій і сценаріїв у runs.csv.
    subset = base if budget == 100 else train_test_split(
        base, test_size=1-budget/100, random_state=split)[0]
    ten = runs.merge(subset[KEY], on=KEY, validate="m:1")
    assert len(ten) == 10 * len(subset)
    rows = []
    for label, train in [("archive", subset), ("ten", ten)]:
        model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=1)
        model.fit(train[KEY], train.total_tons)
        forecast = base[KEY].assign(tons=model.predict(base[KEY]))
        # Для прямого відбору порівнюємо середній тоннаж доступних
        # сценаріїв, щоб окремий вдалий прогін не визначав рішення.
        observed = train.groupby(KEY, as_index=False).total_tons.mean().rename(
            columns={"total_tons": "tons"})
        for method, pool in [("RF", forecast), ("direct", observed)]:
            ranked = pool.sort_values(KEY)
            for plan in (3000, 4000):
                for margin in (0, 5, 7, 10, 15):
                    # Порядок пріоритету незмінний. Спершу самоскиди,
                    # потім навантажувальні механізми й точки розвантаження.
                    best = ranked[ranked.tons >= plan*(100+margin)/100].drop_duplicates(KEY[3:])
                    assert len(best) == 12
                    rows.append(best.assign(budget=budget, split=split, plan=plan,
                        margin=margin, method=method, sample=label))
    return pd.concat(rows)


if __name__ == "__main__":
    NEW.mkdir(parents=True, exist_ok=True)
    tasks = [(100, 0)] + [(b, s) for s in range(42, 72) for b in (25, 50, 75)]
    with ProcessPoolExecutor(7, initializer=prepare) as pool:
        all_rows = pd.concat(pool.map(choose, tasks), ignore_index=True)
    old = pd.read_csv(NEW.parents[1] / "archive/one_series/full_batch/daily.csv")
    check = all_rows.query("sample == 'archive'").merge(old, on=PAIR+KEY[:3], validate="1:1")
    print("Збіг архівних рішень", len(check), flush=True)
    assert len(check) == len(old) == 21840
    all_rows.query("sample == 'ten'").to_csv(NEW / "choices.csv", index=False)
