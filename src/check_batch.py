"""Контрольні прогони нових конфігурацій з повторним використанням попередніх."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/full_batch"
SRC = ROOT / "data/source"
KEY = ["number_of_trucks", "number_of_loaders", "unload_points",
       "external_scale_load", "road_delay_percent"]


def controls():
    """Рівно 100 контрольних прогонів кожної вибраної конфігурації."""
    raw = pd.read_csv(SRC / "batch_control.csv", float_precision="round_trip")
    assert not raw.duplicated(KEY + ["seed"]).any()
    assert raw.groupby(KEY).size().eq(100).all() and raw.seed.between(81000,81099).all()
    return raw


def assess(key):
    # Економічний симулятор працює зі сталим складом техніки весь час перевалки.
    # Мінімальна норма використовується лише для перевірки завершених повних діб.
    from src.dissertation_model import Conditions, simulate
    from src.static_contract_study import specification, observation
    n, l, b, scale, road = key
    conditions = Conditions(external_scale_load=scale, road_delay_percent=road)
    rows = []
    for seed in range(81000, 81100):
        res = simulate(specification(n, l, b, seed), conditions, daily_min_tons=4000)
        row = observation(res, n, l, b)
        rows.append([*key, seed, row["cost_uah"], row["loading_hours"],
                     row["minimum_full_day_tons"], row["first_day_tons"]])
    return rows


def keys(frame):
    return set(frame[KEY].dropna().astype(int).itertuples(index=False, name=None))


def main():
    # Обидва способи використовують спільні прогони. Для відтворення
    # з нуля потрібен зовнішній симулятор перевалки всієї партії.
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    needed = keys(pd.read_csv(OUT / "daily.csv")) | keys(pd.read_csv(OUT / "choices.csv"))
    path = SRC / "batch_control.csv"
    cols = KEY + ["seed","cost","hours","minimum","first"]
    done = keys(controls()) if path.exists() else set()
    todo = sorted(needed - done)
    with ProcessPoolExecutor(6) as pool:
        for i in range(0,len(todo),12):
            rows = [r for block in pool.map(assess, todo[i:i+12]) for r in block]
            pd.DataFrame(rows,columns=cols).to_csv(path,mode="a",header=not path.exists(),index=False)
    assert needed <= keys(controls())


if __name__ == "__main__":
    main()
