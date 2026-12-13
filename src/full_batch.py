"""Вибір техніки для суднової партії 10 000 т за методикою третього розділу."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/full_batch"
SRC = ROOT / "data/source/experiments"
KEY = ["number_of_trucks", "number_of_loaders", "unload_points",
       "external_scale_load", "road_delay_percent"]
CTX = KEY[3:]
ID = ["budget", "split", "plan", "margin", *CTX]


def select(data, grid, train, budget, split, cost_from_physical, jobs=8):
    """Спільне правило відбору для базового та змінених законів розподілу."""
    from src.static_contract_study import TARGETS
    # Спільна багатовихідна регресія для обох норм. Масштабування фізичних
    # показників виконуємо за навчальними даними. Тарифи до ознак не входять.
    scaler = StandardScaler().fit(data[TARGETS])
    args = dict(n_estimators=300, random_state=42, n_jobs=jobs)
    reg = RandomForestRegressor(**args).fit(data[KEY], scaler.transform(data[TARGETS]))
    pred = pd.DataFrame(np.maximum(0, scaler.inverse_transform(reg.predict(grid))), columns=TARGETS)
    del reg
    rf = grid.assign(cost_est=cost_from_physical(pred), tons=pred.minimum_full_day_tons,
                     unseen=~grid.index.isin(train.index))
    # Прямий відбір має доступ лише до тих самих навчальних прогонів.
    # Вартість і мінімум добового тоннажу усереднюємо за десятьма повторами.
    direct = data.groupby(KEY, as_index=False).agg(
        cost_est=("cost_uah", "mean"), tons=("minimum_full_day_tons", "mean"),
        worst=("minimum_full_day_tons", "min")).assign(unseen=False)
    rows = []
    for plan in (4000, 3000):
        # Для додаткового плану 3000 т перераховуємо мітки за фактичним
        # мінімумом серед повних діб. Запас застосовуємо лише до регресії.
        clf = RandomForestClassifier(**args, class_weight="balanced")
        clf.fit(data[KEY], data.minimum_full_day_tons >= plan)
        allowed = clf.predict(grid)
        del clf
        for method, pool in [("RF", rf[allowed]), ("direct", direct[direct.worst >= plan])]:
            for margin in (0, 5, 7, 10, 15):
                ok = pool[pool.tons >= plan * (100 + margin) / 100]
                best = ok.sort_values(["cost_est", *KEY]).drop_duplicates(CTX)
                # Відсутність рішення зберігаємо навіть за дуже високого порога.
                best = grid[CTX].drop_duplicates().merge(best, on=CTX, how="left")
                rows.append(best.drop(columns="worst", errors="ignore").assign(
                    budget=budget, split=split, plan=plan, margin=margin, method=method))
    result = pd.concat(rows, ignore_index=True)
    return result


def main():
    # Зчитуємо дані без запуску генераторів вихідних репозиторіїв.
    econ = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(econ))
    from src.static_contract_study import TARGETS, cost_from_physical
    folder = econ / "results/conditions_contract_ml_2026_11_07"
    raw = pd.read_csv(folder / "physical_runs.csv").rename(
        columns={"trucks": KEY[0], "loaders": KEY[1]})
    raw = raw[raw.phase == "training"].reset_index(drop=True)
    grid = pd.read_csv(Path(sys.argv[2]) / "data/synthetic/scenario_summary.csv")[KEY]
    assert len(grid) == 1836 and not grid.duplicated().any()
    assert len(raw) == 18360 and set(raw.seed) == set(range(1000, 1010))
    assert not raw.duplicated(KEY + ["seed"]).any()
    assert (raw.eligible == (raw.minimum_full_day_tons >= 4000)).all()
    assert np.allclose(cost_from_physical(raw), raw.cost_uah, rtol=0, atol=1e-6)
    # Зберігаємо порядок спостережень оригінальної моделі. За одного поділу
    # усі десять повторів сценарію разом входять до вибірки або залишаються поза нею.
    idx = pd.MultiIndex.from_frame(grid).get_indexer(pd.MultiIndex.from_frame(raw[KEY]))
    assert idx.min() >= 0
    OUT.mkdir(exist_ok=True, parents=True)
    for budget, split in [(100, 0)] + [(b, s) for s in range(42, 72) for b in (25, 50, 75)]:
        path = OUT / f"part_{budget}_{split}.csv"
        if path.exists():
            continue
        train = grid if budget == 100 else train_test_split(
            grid, test_size=1-budget/100, random_state=split)[0]
        data = raw[np.isin(idx, train.index)]
        assert len(data) == 10 * len(train)
        result = select(data, grid, train, budget, split, cost_from_physical)
        if budget == 100:
            ref = pd.read_csv(folder / "decisions_by_conditions.csv")
            check = result.query("plan == 4000 and margin == 0 and method == 'RF'").copy()
            check["ml_configuration"] = check[KEY].astype(int).astype(str).agg("_".join, axis=1)
            test = check.merge(ref, on="ml_configuration", validate="1:1")
            print("Базове відтворення", len(test), flush=True)
            assert len(test) == 12 and np.allclose(test.cost_est, test.predicted_cost, atol=.01, rtol=0)
        result.to_csv(path, index=False)
        print(budget, split, flush=True)


if __name__ == "__main__":
    main()
