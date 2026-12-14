"""Повторні добові симуляції для перевірки рекомендацій за різних рівнів запасу."""
import sys
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT.parents[1] / "results/reserve"
# Ключ однозначно визначає сценарій. Перші три поля задають ресурси,
# решта два описують умови роботи. Порядок полів відповідає входам моделі RF
# і водночас визначає послідовність пріоритетів під час сортування.
KEY = ["number_of_trucks", "number_of_loaders", "unload_points",
       "external_scale_load", "road_delay_percent"]
GROUP = ["target_tons", *KEY[3:]]
REPS = 200


def init_worker():
    """Підготовка функції симуляції окремо в кожному робочому процесі."""
    global simulate
    # Завантажуємо тільки функції симулятора. Кожен процес має
    # власний стан генератора, який задається перед кожним прогоном.
    sys.path.insert(0, str(ROOT / "src"))
    from simulation.digital_twin import run_scenario
    simulate = run_scenario


def batch(item):
    """Двісті прогонів однієї комбінації ресурсів та умов."""
    number, key = item
    rows = []
    for i in range(REPS):
        # Номер сценарію задає окремий блок із REPS початкових значень.
        # За незмінного набору ключів і числа повторів кожний прогін можна відтворити
        # незалежно від порядку, у якому операційна система запускає процеси.
        seed = 2026121300 + number * REPS + i
        random.seed(seed)
        # Передаємо параметри за іменами. Порядок полів у KEY відрізняється
        # від порядку аргументів run_scenario.
        summary, trips = simulate(**dict(zip(KEY, key)))
        # Звіряємо добовий підсумок із завершеними доставками цього прогону.
        # Симулятор округлює загальний тоннаж до 0,1 т.
        assert len(trips) == summary["total_trips"]
        assert abs(trips.cargo_weight.sum() - summary["total_tons"]) < .05001
        rows.append([*key, seed, summary["total_tons"], summary["total_trips"],
                     summary["average_cycle_time"], summary["avg_wait_unload"]])
    return rows


if __name__ == "__main__":
    # Початкове значення кожного блоку збережено у відповідному рядку
    # контрольної таблиці. Так відтворюємо прогони без старих рекомендацій.
    ref = pd.read_csv(OUT / "runs.csv")
    jobs = []
    for key, group in ref.groupby(KEY):
        first = int(group.seed.min())
        assert set(group.seed) == set(range(first, first+REPS))
        assert (first-2026121300) % REPS == 0
        jobs.append(((first-2026121300)//REPS,key))
    with ProcessPoolExecutor(6, initializer=init_worker) as pool:
        rows = [row for block in pool.map(batch,jobs) for row in block]
    got = pd.DataFrame(rows,columns=ref.columns)
    pd.testing.assert_frame_equal(got.sort_values("seed").reset_index(drop=True),
                                  ref.sort_values("seed").reset_index(drop=True),
                                  check_dtype=False,rtol=0,atol=1e-7)
