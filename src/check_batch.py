"""Читання незалежного контролю для перевалки партії."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]

SRC = ROOT / "data/source"
KEY = ["number_of_trucks", "number_of_loaders", "unload_points",
       "external_scale_load", "road_delay_percent"]


def controls(repeat=False):
    """Рівно 100 контрольних прогонів кожної вибраної конфігурації."""
    first = 181000 if repeat else 81000
    name = "repeat_control.csv" if repeat else "batch_control.csv"
    raw = pd.read_csv(SRC / name, float_precision="round_trip")
    assert not raw.duplicated(KEY + ["seed"]).any()
    assert raw.groupby(KEY).size().eq(100).all() and raw.seed.between(first,first+99).all()
    return raw


def assess(key, first=81000):
    # Економічний симулятор працює зі сталим складом техніки весь час перевалки.
    # Мінімальна норма використовується лише для перевірки завершених повних діб.
    from src.dissertation_model import Conditions, simulate
    from src.static_contract_study import specification, observation
    n, l, b, scale, road = key
    conditions = Conditions(external_scale_load=scale, road_delay_percent=road)
    rows = []
    for seed in range(first, first+100):
        res = simulate(specification(n, l, b, seed), conditions, daily_min_tons=4000)
        row = observation(res, n, l, b)
        rows.append([*key, seed, row["cost_uah"], row["loading_hours"],
                     row["minimum_full_day_tons"], row["first_day_tons"]])
    return rows


if __name__=="__main__":
    # За наявності зовнішньої моделі повторюємо лише спостереження статті.
    import sys
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
    from functools import partial
    repeat="--repeat" in sys.argv[2:]
    ref=controls(repeat)
    simulate_key=partial(assess,first=181000 if repeat else 81000)
    keys=ref[KEY].drop_duplicates().itertuples(index=False,name=None)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=[row for block in pool.map(simulate_key,keys) for row in block]
    got=pd.DataFrame(rows,columns=ref.columns)
    order=KEY+["seed"]
    pd.testing.assert_frame_equal(ref.sort_values(order).reset_index(drop=True),
        got.sort_values(order).reset_index(drop=True),check_dtype=False,rtol=0,atol=1e-6)
    print("Перевірено прогонів",len(got))
