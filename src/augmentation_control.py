"""Незалежний контроль для порівняння навчальних масивів."""
import sys
from pathlib import Path
import pandas as pd
from check_batch import SRC, ROOT, KEY
from distribution_sim import run, OUT

DEST = ROOT / "results/augmentation"

if __name__ == "__main__":
    # Шлях до transport-economic-optimization, версія 40dfd5b.
    sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
    DEST.mkdir(exist_ok=True)
    grid = pd.read_csv(SRC/"grid.csv")[KEY]
    # На повній сітці маємо незалежні десять прогонів на сценарій.
    # Для вибраних рішень доповнюємо збережені 100 контрольних прогонів,
    # лише якщо таких комбінацій у вихідному файлі ще немає.
    if len(sys.argv)==2:
        name, seeds = "grid_control", range(82000,82010)
    else:
        name, seeds = "extra_control", range(81000,81100)
        grid = pd.read_csv(DEST/"choices.csv")[KEY].drop_duplicates()
        existing = pd.read_csv(OUT/"control.csv").query("law=='lognormal'")
        grid = grid.merge(existing[KEY].drop_duplicates(),how="left",indicator=True)
        grid = grid[grid._merge=="left_only"][KEY]
    dest = DEST/(name+".csv")
    if dest.exists():
        old = pd.read_csv(dest)
        assert old.groupby(KEY).size().eq(len(seeds)).all()
        grid = grid.merge(old[KEY].drop_duplicates(),how="left",indicator=True)
        grid = grid[grid._merge=="left_only"][KEY]
    jobs = [("lognormal",tuple(map(int,key)),list(seeds)) for key in grid.itertuples(index=False,name=None)]
    print(name,len(jobs),flush=True)
    if jobs:
        run(jobs,dest)
