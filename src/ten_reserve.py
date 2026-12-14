"""Перевірка запасів 0–5 % за повної сітки сценаріїв."""
import sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from check_batch import keys, KEY, SRC
from ten_series import NEW

sys.path.insert(0, str(SRC.parent / "src/analysis"))
import repeat_daily as day


if __name__ == "__main__":
    # Із п'яти контрольних рядків залишаємо по одному рішенню.
    # Сам контроль тут інший, по 200 повторів на унікальний сценарій.
    choices = pd.read_csv(SRC / "daily_series/decisions.csv").query(
        "model == 'ten' and seed == 10000")
    previous = pd.read_csv(SRC / "daily_reserve/choices.csv").rename(
        columns={"target_tons":"plan","margin_pct":"margin"})
    old = pd.read_csv(SRC / "daily_reserve/runs.csv")
    missing = sorted(keys(choices) - keys(old))
    print(len(missing), flush=True)
    # Для нових конфігурацій виділяємо окремі блоки seed поза обома
    # попередніми добовими експериментами. Спільні конфігурації не дублюємо.
    with ProcessPoolExecutor(6, initializer=day.init_worker) as pool:
        rows = [r for part in pool.map(day.batch, enumerate(missing, 2000)) for r in part]
    extra = pd.DataFrame(rows, columns=old.columns)
    extra.to_csv(NEW / "reserve_extra.csv", index=False)
    runs = pd.concat([old,extra])
    assert runs.seed.is_unique and runs.groupby(KEY).size().eq(200).all()
    results = []
    for name, frame in [("archive",previous), ("ten",choices)]:
        checked = frame[KEY+["plan","margin"]].merge(runs,on=KEY)
        assert len(checked) == 144*200
        results.append(checked.assign(miss=checked.total_tons < checked.plan).groupby(
            ["plan","margin"]).miss.sum().rename(name))
    table = pd.concat(results,axis=1)
    table.to_csv(NEW / "reserve.csv")
    print(table)
