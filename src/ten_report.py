"""Парна оцінка за тих самих поділів, зовнішніх умов і контрольних seed."""
import numpy as np
import pandas as pd
from ten_controls import controls
from ten_series import NEW, OUT, KEY, PAIR, SRC
from compare_batch import GROUP
from inference import holm, sign, B


def main():
    raw = controls()
    matrix = raw.pivot(index=KEY, columns="seed", values="cost")
    old = pd.read_csv(NEW.parents[1] / "archive/one_series/full_batch/paired.csv")
    data = pd.read_csv(NEW / "choices.csv").merge(old, on=PAIR, validate="1:1")
    assert len(data) == 21840
    data["config"] = data[KEY[:3]].astype(str).agg("_".join, axis=1)
    data["changed"] = data.config != data.config_daily
    # Добові перевірки охоплюють одну добу. Для партії окремо
    # перевіряємо найменший тоннаж серед усіх повних діб.
    test = pd.read_csv(SRC / "daily_series/runs.csv").query("10000 <= seed <= 10004")
    for plan in (3000, 4000):
        group = raw.assign(miss=raw.minimum < plan).groupby(KEY)
        checks = group.agg(cost_ten=("cost","mean"), failures_ten=("miss","sum"))
        checks["day_miss"] = (test.total_tons < plan).groupby([test[k] for k in KEY]).sum()
        mask = data.plan == plan
        data.loc[mask, checks.columns] = checks.reindex(
            pd.MultiIndex.from_frame(data.loc[mask, KEY])).to_numpy()
    assert data.cost_ten.notna().all()
    data["risk_ten"] = data.failures_ten > 0
    data["delta"] = data.cost_ten - data.cost_daily
    data["gap"] = data.cost_ten - data.cost_batch
    assert data.loc[~data.changed, "delta"].abs().max() < 1e-6
    data.to_csv(NEW / "paired.csv", index=False)
    summary = data.groupby(GROUP).agg(n=("split","size"), changed=("changed","sum"),
        old=("cost_daily","mean"), ten=("cost_ten","mean"), delta=("delta","mean"),
        batch=("cost_batch","mean"), gap=("gap","mean"), risk_old=("risk_daily","sum"),
        risk_ten=("risk_ten","sum"), failures_old=("failures_daily","sum"),
        failures_ten=("failures_ten","sum"), day_miss=("day_miss","sum"))
    summary.to_csv(NEW / "summary.csv",float_format="%.6f")
    # Для кожного методу відновлюємо вартість за кожним із 100 seed.
    # Ваги однакові для обох вибірок. Дванадцять умов є фіксованими.
    rng = np.random.default_rng(20261214)
    w, v = [rng.multinomial(n, np.full(n,1/n), size=B)/n for n in (30,100)]
    stats, reps = [], []
    for g, block in data.query("budget < 100").groupby(GROUP):
        block = block.sort_values(["split", *KEY[3:]])
        prev = block[KEY].copy()
        prev[KEY[:3]] = block.config_daily.str.split("_",expand=True).astype(int).values
        def costs(keys):
            return matrix.reindex(pd.MultiIndex.from_frame(keys)).to_numpy()
        x = (costs(block[KEY])-costs(prev)).reshape(30,12,100).mean(axis=1)
        assert abs(x.mean()-summary.loc[g,"delta"]) < 1e-6
        reps.append(np.concatenate([((w[i:i+2000]@x)*v[i:i+2000]).sum(axis=1)
                                    for i in range(0,B,2000)]))
        diff = block.risk_ten.astype(int)-block.risk_daily.astype(int)
        stats.append([*g, x.mean(), *sign(diff.groupby(block.split).sum().values)])
    out = pd.DataFrame(stats,columns=GROUP+["delta","risk_up","risk_down","p"])
    out["holm"] = holm(out.p)
    # Спільні межі для всіх 60 контрастів вартості за неповних даних.
    z = np.array(reps)
    se = z.std(axis=1,ddof=1)
    critical = np.quantile(np.max(abs(z-out.delta.to_numpy()[:,None])/np.maximum(
        se[:,None],1e-9),axis=0),.95)
    out["low"] = out.delta-critical*se
    out["high"] = out.delta+critical*se
    out.to_csv(NEW / "intervals.csv", index=False)
    print(len(raw),critical)
    print(out.query("low > 0.0001 or high < -0.0001 or holm < 0.05").to_string(index=False))


if __name__ == "__main__":
    main()
