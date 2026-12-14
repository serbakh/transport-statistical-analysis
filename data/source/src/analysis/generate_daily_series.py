"""Повні добові серії для порівняння обсягів навчальних даних."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
import pandas as pd
import repeat_daily as daily

OUT = Path(__file__).resolve().parents[2] / "experiments/daily_series"
TRAIN = list(range(1000, 1010))
TEST = list(range(10000, 10005))
KEY = daily.KEY


def run(seed):
    # Порядок сценаріїв фіксуємо сортуванням. Генератор ініціалізуємо лише
    # на початку серії. Наступний сценарій продовжує потік випадкових чисел.
    # Різні процеси не поділяють стан генератора між собою.
    grid = pd.read_csv(daily.ROOT / "data/synthetic/scenario_summary.csv")[KEY]
    assert len(grid) == 1836 and not grid.duplicated().any()
    random.seed(seed)
    rows = []
    for key in grid.sort_values(KEY).itertuples(index=False, name=None):
        # Використовуємо початкову модель без зміни тривалості доби, черг
        # чи правил обліку рейсів. Окремі рейси потрібні лише для звіряння.
        result, trips = daily.simulate(**dict(zip(KEY, key)))
        assert len(trips) == result["total_trips"]
        assert abs(trips.cargo_weight.sum() - result["total_tons"]) < .05001
        rows.append(dict(seed=seed, **result))
    print(seed, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    # Використовуємо наявний завантажувач симулятора. Він не запускає
    # початковий пакетний експеримент і не перезаписує його таблиці.
    with ProcessPoolExecutor(8, initializer=daily.init_worker) as pool:
        data = pd.DataFrame(row for group in pool.map(run, TRAIN + TEST) for row in group)
    assert len(data) == 27540 and not data.duplicated(["seed", *KEY]).any()
    data.to_csv(OUT / "runs.csv", index=False)
