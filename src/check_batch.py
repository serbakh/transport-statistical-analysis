"""Читання незалежного контролю для перевалки партії."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]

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


if __name__=="__main__":
    # За наявності зовнішньої моделі повторюємо лише спостереження статті.
    import sys
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
    ref=controls()
    keys=ref[KEY].drop_duplicates().itertuples(index=False,name=None)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=[row for block in pool.map(assess,keys) for row in block]
    got=pd.DataFrame(rows,columns=ref.columns)
    order=KEY+["seed"]
    pd.testing.assert_frame_equal(ref.sort_values(order).reset_index(drop=True),
        got.sort_values(order).reset_index(drop=True),check_dtype=False,rtol=0,atol=1e-6)
    print("Перевірено прогонів",len(got))
