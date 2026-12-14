"""Порівняння прямого відбору та RF на нових добових прогонах."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from repeat_daily import KEY, ROOT, REPS, init_worker, batch, select

OUT = ROOT / "experiments/method_comparison"
ID = ["budget", "margin_pct", "target_tons", *KEY[3:]]


def decisions():
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor

    base = pd.read_csv(ROOT / "data/synthetic/scenario_summary.csv")
    train, _ = train_test_split(base, test_size=.25, random_state=42)
    # За повної сітки відтворюємо авторські рекомендації разом із перевіркою
    # на відповідність збереженій таблиці для запасу 5 %.
    full = select()
    rows = [full[full.margin_pct.isin([0, 3, 5])].assign(budget=100, method="RF")]
    # За скороченого бюджету обидва способи отримують ті самі 1377 спостережень.
    # Ліс може прогнозувати також для конфігурацій, яких немає в цій вибірці.
    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(train[KEY], train.total_tons)
    for budget, method, pool, values in [
        (100, "direct", base, base.total_tons),
        (75, "direct", train, train.total_tons),
        (75, "RF", base, model.predict(base[KEY])),
    ]:
        ranked = pool[KEY].assign(forecast=values).sort_values(KEY)
        for target in (3000, 4000):
            for margin in (0, 3, 5):
                # Пріоритети послідовні. Спочатку мінімізуємо кількість самоскидів,
                # далі навантажувальних механізмів, потім точок розвантаження.
                ok = ranked[ranked.forecast >= target * (1 + margin / 100)]
                best = ok.drop_duplicates(KEY[3:])
                assert len(best) == 12
                rows.append(best.assign(target_tons=target, margin_pct=margin,
                                        budget=budget, method=method))
    data = pd.concat(rows, ignore_index=True)
    data["unseen"] = (data.budget == 75) & ~pd.MultiIndex.from_frame(
        data[KEY]).isin(pd.MultiIndex.from_frame(train[KEY]))
    assert len(data) == 288 and not data.duplicated(ID + ["method"]).any()
    return data


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = decisions()
    keys = sorted(set(data[KEY].itertuples(index=False, name=None)))
    print(len(keys), "x", REPS, flush=True)
    # Однаковим рішенням відповідають ті самі контрольні прогони.
    # Починаємо з блоку 1000, щоб уникнути повторення зерен daily_reserve.
    with ProcessPoolExecutor(max_workers=5, initializer=init_worker) as pool:
        runs = [row for block in pool.map(batch, enumerate(keys, 1000)) for row in block]
    raw = pd.DataFrame(runs, columns=KEY + ["seed", "total_tons", "total_trips",
                                            "average_cycle_time", "avg_wait_unload"])
    assert raw.seed.is_unique and len(raw) == len(keys) * REPS
    raw.to_csv(OUT / "runs.csv", index=False)
    # Перевіряємо саме виконання плану. Запас застосовано лише під час відбору.
    results = data.merge(raw, on=KEY)
    results["miss"] = results.total_tons < results.target_tons
    stats = results.groupby(ID + ["method"]).agg(
        trials=("miss", "size"), misses=("miss", "sum"), mean_tons=("total_tons", "mean"))
    assert (stats.trials == REPS).all()
    data = data.join(stats, on=ID + ["method"])
    other = data[data.method == "direct"][ID + KEY[:3]]
    pair = data.merge(other, on=ID, suffixes=("", "_direct"), validate="m:1")
    pair["same"] = (pair[KEY[:3]].values == pair[[k + "_direct" for k in KEY[:3]]].values).all(axis=1)
    pair["same"] = pair.groupby(ID)["same"].transform("all")
    pair.to_csv(OUT / "choices.csv", index=False)
    report = pair.groupby(ID[:3] + ["method"]).agg(
        same=("same", "sum"), unseen=("unseen", "sum"), misses=("misses", "sum"),
        trials=("trials", "sum"), trucks=(KEY[0], "sum"),
        loaders=(KEY[1], "sum"), points=(KEY[2], "sum"))
    report.to_csv(OUT / "summary.csv")


if __name__ == "__main__":
    main()
