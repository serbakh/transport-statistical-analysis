"""Відбір за десятьма серіями."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from check_batch import SRC, OUT, KEY
from compare_batch import PAIR


def prepare():
    global base, runs
    base = pd.read_csv(SRC / "grid.csv")
    data = pd.read_csv(SRC / "daily_runs.csv")
    # П'ять контрольних серій не потрапляють до навчання чи прямого відбору.
    runs = data[data.seed.between(1000, 1009)]
    assert len(runs) == 18360 and not runs.duplicated(KEY + ["seed"]).any()


def choose(item):
    budget, split = item
    # Індекси ділимо до приєднання повторів.
    # Для нового лісу зберігаємо порядок серій і сценаріїв у runs.csv.
    subset = base if budget == 100 else train_test_split(
        base, test_size=1-budget/100, random_state=split)[0]
    train = runs.merge(subset[KEY], on=KEY, validate="m:1")
    assert len(train) == 10 * len(subset)
    rows = []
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
                    margin=margin, method=method))
    # Додаткові рівні запасу 1–4 % перевіряємо лише для повної сітки.
    if budget == 100:
        reserve = []
        for plan in (3000, 4000):
            for margin in range(6):
                ok = forecast[forecast.tons >= plan * (100 + margin) / 100]
                best = ok.sort_values(KEY).drop_duplicates(KEY[3:])
                assert len(best) == 12
                reserve.append(best.assign(target_tons=plan, margin_pct=margin))
        dest = OUT.parent / "reserve"
        dest.mkdir(exist_ok=True)
        table = pd.concat(reserve).rename(columns={"tons":"forecast"})
        table[KEY + ["target_tons","margin_pct","forecast"]].to_csv(dest / "choices.csv",index=False)
    return pd.concat(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(100, 0)] + [(b, s) for s in range(42, 72) for b in (25, 50, 75)]
    with ProcessPoolExecutor(7, initializer=prepare) as pool:
        all_rows = pd.concat(pool.map(choose, tasks), ignore_index=True)
    assert len(all_rows) == 21840 and not all_rows.duplicated(PAIR).any()
    all_rows.to_csv(OUT / "daily.csv", index=False)
