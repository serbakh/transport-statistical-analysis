"""Регресія тоннажу, класифікація вузької ланки та відбір техніки."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score
from generate_daily_series import KEY, OUT, TRAIN, TEST, daily


def evaluate(name, train, test, metrics, decisions):
    # Усі прогони зберігаємо окремими рядками. Усереднення до навчання
    # приховало б мінливість тоннажу й зміну вузької ланки одного сценарію.
    params = dict(n_estimators=300, random_state=42, n_jobs=4)
    reg = RandomForestRegressor(**params).fit(train[KEY], train.total_tons)
    clf = RandomForestClassifier(**params, class_weight="balanced").fit(
        train[KEY], train.bottleneck)
    # Ознаки повторюються у п'яти контрольних серіях. Прогнозуємо один раз
    # для кожного сценарію, але похибки обчислюємо за всіма спостереженнями.
    grid = test[KEY].drop_duplicates().sort_values(KEY).copy()
    grid["forecast"] = reg.predict(grid)
    grid["label"] = clf.predict(grid[KEY])
    check = test.merge(grid, on=KEY, validate="m:1")
    assert len(check) == 9180 and len(grid) == 1836
    for seed, part in [("all", check), *check.groupby("seed")]:
        metrics.append(dict(model=name, control=seed, n_train=len(train),
            mae=mean_absolute_error(part.total_tons, part.forecast),
            r2=r2_score(part.total_tons, part.forecast),
            accuracy=accuracy_score(part.bottleneck, part.label),
            macro_f1=f1_score(part.bottleneck, part.label, average="macro")))
    # Класифікатор оцінюємо окремо. Для відбору ресурсів використовуємо
    # лише прогноз тоннажу та початковий порядок пріоритетів добової моделі.
    for plan in (3000, 4000):
        for margin in range(6):
            pick = grid[grid.forecast >= plan * (1 + margin / 100)].drop_duplicates(KEY[3:])
            assert len(pick) == 12
            actual = pick.merge(test[KEY + ["seed", "total_tons"]], on=KEY, validate="1:m")
            assert len(actual) == 60
            decisions.append(actual.assign(model=name, plan=plan, margin=margin,
                                           miss=actual.total_tons < plan))


if __name__ == "__main__":
    data = pd.read_csv(OUT / "runs.csv")
    test = data[data.seed.isin(TEST)]
    metrics, decisions = [], []
    # Початковий архів дає окрему точку відліку. Десять нових одиночних
    # моделей показують, як змінюється результат залежно від вибору серії.
    archive = pd.read_csv(daily.ROOT / "data/synthetic/scenario_summary.csv")
    samples = [("archive", archive)] + [(str(s), data[data.seed == s]) for s in TRAIN]
    samples.append(("ten", data[data.seed.isin(TRAIN)]))
    for name, sample in samples:
        print(name, flush=True)
        evaluate(name, sample, test, metrics, decisions)
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
    rows = pd.concat(decisions, ignore_index=True)
    rows.to_csv(OUT / "decisions.csv", index=False)
    # Ділимо суму ресурсів на п'ять повторів, щоб кожне рішення врахувати
    # лише раз. Кількість невиконань рахуємо за всіма 60 перевірками.
    summary = rows.groupby(["model", "plan", "margin"]).agg(
        misses=("miss", "sum"), trials=("miss", "size"),
        **{k: (k, "sum") for k in KEY[:3]})
    summary[KEY[:3]] //= len(TEST)
    summary.to_csv(OUT / "summary.csv")
