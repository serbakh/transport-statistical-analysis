"""Контроль перевалки 10 000 т для нових добових рекомендацій."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from check_batch import OUT, KEY, prior, assess, keys
from ten_series import NEW


def controls():
    # Кожне поєднання умов, техніки та seed використовуємо один раз,
    # навіть якщо його обирали в кількох експериментах.
    files = [OUT / "additional_runs.csv", OUT / "daily_runs.csv", NEW / "extra.csv"]
    raw = pd.concat([prior(), *[pd.read_csv(f) for f in files if f.exists()]]).drop_duplicates()
    assert not raw.duplicated(KEY+["seed"]).any()
    assert raw.groupby(KEY).size().eq(100).all() and raw.seed.between(81000, 81099).all()
    return raw


if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    raw = controls()
    missing = sorted(keys(pd.read_csv(NEW / "choices.csv")) - keys(raw))
    print("Нових конфігурацій", len(missing), flush=True)
    # Викликаємо той самий симулятор і seed 81000–81099, що в check_batch.
    path = NEW / "extra.csv"
    with ProcessPoolExecutor(7) as pool:
        for start in range(0, len(missing), 14):
            rows = [r for block in pool.map(assess, missing[start:start+14]) for r in block]
            pd.DataFrame(rows, columns=raw.columns).to_csv(
                path, mode="a", index=False, header=not path.exists())
            print(len(rows), flush=True)
