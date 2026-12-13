"""Контрольні прогони нових конфігурацій з повторним використанням попередніх."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import sleep
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/full_batch"
SRC = ROOT / "data/source/experiments"
KEY = ["number_of_trucks", "number_of_loaders", "unload_points",
       "external_scale_load", "road_delay_percent"]


def prior():
    return pd.concat([pd.read_csv(SRC / name) for name in
                      ("repeated_cost/runs.csv", "budget_cost/additional_runs.csv",
                       "margin_cost/additional_runs.csv")], ignore_index=True)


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
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    old = prior()
    path = OUT / "additional_runs.csv"
    done = keys(old)
    if path.exists():
        done.update(keys(pd.read_csv(path)))
    # За наявності готової таблиці повторний запуск можливий без проміжних частин.
    choices = OUT / "choices.csv"
    parts = set()
    with ProcessPoolExecutor(max_workers=6) as pool:
        while True:
            files = {choices} if choices.exists() else set(OUT.glob("part_*.csv"))
            fresh = files - parts
            if fresh:
                data = pd.concat([pd.read_csv(f) for f in sorted(fresh)])
                new = sorted(keys(data) - done)
                print(len(files), "нових складів", len(new), flush=True)
                # Пакети зберігаємо окремо, щоб перезапуск не дублював симуляції.
                for start in range(0, len(new), 12):
                    batch = new[start:start+12]
                    rows = [r for block in pool.map(assess, batch) for r in block]
                    pd.DataFrame(rows, columns=old.columns).to_csv(
                        path, mode="a", index=False, header=not path.exists())
                    done.update(batch)
                parts.update(fresh)
            if choices.exists() or len(parts) == 91:
                break
            sleep(3)
    if not choices.exists():
        pd.concat([pd.read_csv(p) for p in sorted(parts)]).to_csv(choices, index=False)


if __name__ == "__main__":
    main()
