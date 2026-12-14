"""Повторні добові симуляції для перевірки рекомендацій за різних рівнів запасу."""
import ast
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/daily_reserve"
# Ключ однозначно визначає сценарій. Перші три поля задають ресурси,
# решта два описують умови роботи. Порядок полів відповідає входам моделі RF
# і водночас визначає послідовність пріоритетів під час сортування.
KEY = ["number_of_trucks", "number_of_loaders", "unload_points",
       "external_scale_load", "road_delay_percent"]
GROUP = ["target_tons", *KEY[3:]]
REPS = 200


def select():
    """Відбір техніки для двох планів, шести порогів і 12 поєднань зовнішніх умов."""
    import joblib
    base = pd.read_csv(ROOT / "data/synthetic/scenario_summary.csv")
    # Повний перебір охоплює 17 × 3 × 3 конфігурацій ресурсів і 3 × 4 зовнішніх умов.
    # Дублікати могли б приховати відсутність однієї з комбінацій.
    assert len(base) == 1836 and not base.duplicated(KEY).any()
    # Для відтворення авторських прогнозів використовуємо збережену модель RF.
    # Її навчено у scikit-learn 1.9.0. Завантажувати слід лише довірений файл joblib.
    # Один потік забезпечує сталий порядок додавання прогнозів окремих дерев.
    model = joblib.load(ROOT / "models/total_tons_model.joblib")
    model.n_jobs = 1
    # Для всіх порогів прогнозуємо тоннаж один раз. План і запас впливають
    # на вибір конфігурації після прогнозування та не входять до ознак моделі.
    pool = base[KEY].copy()
    pool["forecast"] = model.predict(pool)
    choices = []
    for target in (3000, 4000):
        for margin in range(6):
            # Наприклад, для плану 4000 т і запасу 5 % поріг становить 4200 т.
            # Порівнюємо з прогнозом повної точності до округлення для звіту.
            eligible = pool[pool.forecast >= target * (1 + margin / 100)]
            # Серед допустимих варіантів першими йдуть ті, що потребують менше
            # самоскидів, потім мехлопат, потім точок розвантаження. Для кожної
            # пари зовнішніх умов залишаємо перший рядок у цьому порядку.
            selected = eligible.sort_values(KEY).drop_duplicates(KEY[3:])
            # Якщо хоча б для однієї пари умов рішення відсутнє, зупиняємо розрахунок.
            # Інакше порівняння запасів охоплювало б різні набори умов.
            assert len(selected) == 12
            choices.append(selected.assign(target_tons=target, margin_pct=margin))
    choices = pd.concat(choices, ignore_index=True)
    # Контроль за вихідною таблицею для 5 %. Перевіряємо склад техніки
    # і прогноз для кожного з 24 рішень. Допуск у пів десятої тонни
    # враховує округлення у файлі рекомендацій і похибку подання чисел.
    ref = pd.read_csv(ROOT / "data/ml/resource_recommendations.csv")
    check = choices[choices.margin_pct == 5].merge(ref, on=["target_tons", *KEY], validate="1:1")
    print(len(check), abs(check.forecast - check.predicted_total_tons).max(), flush=True)
    assert len(check) == 24 and (abs(check.forecast - check.predicted_total_tons) < .05001).all()
    return choices


def init_worker():
    """Підготовка функції симуляції окремо в кожному робочому процесі."""
    global simulate
    # Звичайний імпорт digital_twin.py запускає генерацію всієї навчальної вибірки.
    # Тому розбираємо синтаксичне дерево й виконуємо початкову частину модуля
    # до визначення run_scenario включно. Пакетний запуск і запис файлів ідуть далі.
    path = ROOT / "src/simulation/digital_twin.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    end = next(i for i, n in enumerate(tree.body)
               if isinstance(n, ast.FunctionDef) and n.name == "run_scenario")
    tree.body = tree.body[:end + 1]
    # Окремий простір імен зберігає константи й функції, потрібні симулятору.
    # Після зміни структури digital_twin.py слід перевірити межу цього фрагмента.
    scope = {}
    exec(compile(tree, str(path), "exec"), scope)
    simulate = scope["run_scenario"]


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


def main():
    """Організація паралельних прогонів і збереження результатів."""
    choices = select()
    # Кілька порогів можуть дати ту саму рекомендацію. За однакових п’яти
    # параметрів моделюємо добу лише для одного набору повторів. Сортування
    # фіксує відповідність між ключем сценарію та блоком початкових значень.
    keys = sorted(set(choices[KEY].itertuples(index=False, name=None)))
    print(len(keys), "unique scenarios", len(keys)*REPS, "runs", flush=True)
    rows = []
    # Паралельно обробляємо різні сценарії. Кожний процес має власний стан
    # генератора та окремий список рейсів. map повертає результати за порядком ключів.
    with ProcessPoolExecutor(max_workers=5, initializer=init_worker) as workers:
        for result in workers.map(batch, enumerate(keys)):
            rows.extend(result)
    runs = pd.DataFrame(rows, columns=[*KEY, "seed", "total_tons", "total_trips",
                                       "average_cycle_time", "avg_wait_unload"])
    assert runs.seed.is_unique and len(runs) == len(keys)*REPS
    # У runs.csv один рядок описує один модельний день. У choices.csv один
    # рядок відповідає рішенню для конкретного плану, запасу та зовнішніх умов.
    OUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / "runs.csv", index=False)
    choices.to_csv(OUT / "choices.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
