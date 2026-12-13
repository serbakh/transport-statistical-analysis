"""Доповнення контролю конфігураціями добового відбору за нових порогів."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from check_batch import OUT, keys, prior, assess


def main():
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    raw = prior()
    path = OUT / "daily_runs.csv"
    # Використовуємо всі наявні записи. Якщо розрахунок двох серій виконувався
    # паралельно, тотожність спільних результатів перевіряє compare_batch.py.
    done = keys(raw)
    for file in (OUT / "additional_runs.csv", path):
        if file.exists():
            done.update(keys(pd.read_csv(file)))
    new = sorted(keys(pd.read_csv(OUT / "daily.csv")) - done)
    print(len(new), flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i in range(0, len(new), 12):
            rows = [r for block in pool.map(assess, new[i:i+12]) for r in block]
            pd.DataFrame(rows, columns=raw.columns).to_csv(
                path, mode="a", index=False, header=not path.exists())


if __name__ == "__main__":
    main()
