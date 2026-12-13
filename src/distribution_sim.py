"""Заміна розподілів часу в економічній моделі без редагування її файлів."""
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/distributions"
LAWS = ("triangular", "lognormal")
KEY = ["number_of_trucks", "number_of_loaders", "unload_points",
       "external_scale_load", "road_delay_percent"]
TARGETS = ["loading_hours", "trips", "truck_hours", "loader_hours", "loader_active_hours",
           "scale_hours", "feeder_hours", "feeder_active_hours", "first_day_tons",
           "minimum_full_day_tons"]
NORMAL = NormalDist()


@lru_cache(None)
def params(a, b):
    # Для U(a,b) дисперсія дорівнює (b-a)²/12. Для симетричного трикутного
    # закону з півшириною h вона дорівнює h²/6. Параметри логарифма часу
    # одержуємо з тих самих двох моментів до штатного округлення до 0,1 хв.
    m, var = (a+b)/2, (b-a)**2/12
    s2 = math.log1p(var/m**2)
    return m, math.sqrt(6*var), math.log(m)-s2/2, math.sqrt(s2)


class Stream(random.Random):
    law = "uniform"

    def uniform(self, a, b):
        # Підміняємо лише три інтервали тривалостей. Маса і частка затримки
        # зберігають вихідні межі. Одна квантиль на один виклик підтримує
        # парність потоків для спільних номерів рейсів кожного самоскида.
        if self.law == "uniform" or (a, b) not in ((8, 10), (18, 25), (12, 15)):
            return super().uniform(a, b)
        m, h, mu, sigma = params(a, b)
        u = self.random()
        if self.law == "triangular":
            return m+h*(math.sqrt(2*u)-1 if u < .5 else 1-math.sqrt(2*(1-u)))
        return math.exp(mu + sigma*NORMAL.inv_cdf(max(u, 2**-54)))


def worker(job):
    from src import dissertation_model as model
    from src.static_contract_study import specification, observation
    law, key, seeds = job
    Stream.law = law
    # Локальна заміна в пам’яті робочого процесу. Модуль random Python
    # та файли першоджерела залишаються без змін.
    model.random = SimpleNamespace(Random=Stream)
    n, l, b, scale, road = key
    cond = model.Conditions(external_scale_load=scale, road_delay_percent=road)
    rows = []
    for seed in seeds:
        result = model.simulate(specification(n, l, b, seed), cond, daily_min_tons=4000)
        row = observation(result, n, l, b)
        rows.append([law, *key, seed, *[row[t] for t in TARGETS], row["cost_uah"]])
    return rows


def run(jobs, path):
    import csv
    with ProcessPoolExecutor(max_workers=9) as pool:
        with path.open("a", newline="") as f:
            writer = csv.writer(f)
            if not f.tell():
                writer.writerow(["law", *KEY, "seed", *TARGETS, "cost_uah"])
            for i, block in enumerate(pool.map(worker, jobs), 1):
                writer.writerows(block)
                if i % 100 == 0:
                    f.flush()
                    print(i, len(jobs), flush=True)


def main():
    import pandas as pd
    econ = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(econ))
    OUT.mkdir(exist_ok=True, parents=True)
    base = pd.read_csv(econ / "results/conditions_contract_ml_2026_11_07/physical_runs.csv")
    base = base[base.phase == "training"].rename(columns={"trucks": KEY[0], "loaders": KEY[1]})
    # Порядок відтворює навчальну таблицю третього розділу.
    path = OUT / "training.csv"
    if sys.argv[2] == "train":
        keys = list(base[KEY].drop_duplicates().itertuples(index=False, name=None))
        assert len(keys) == 1836
        seeds = range(1000, 1010)
    else:
        path = OUT / "control.csv"
        # У перенесенні перевіряємо всі початкові склади, у повторному навчанні
        # додаємо нові. Раз обчислений результат використовуємо для всіх поділів.
        base_choice = pd.read_csv(OUT.parent / "full_batch/choices.csv")
        needed = {}
        for law in LAWS:
            file = OUT / f"{law}.csv"
            if file.exists():
                parts = [file]
            else:
                parts = sorted(OUT.glob(f"part_{law}_*.csv"))
            choice = pd.concat([base_choice] + [pd.read_csv(p) for p in parts])
            needed[law] = sorted(set(choice[KEY].astype(int).itertuples(index=False, name=None)))
        seeds = range(81000, 81100)
    done = set()
    if path.exists():
        df = pd.read_csv(path)
        assert not df.duplicated(["law", *KEY, "seed"]).any()
        done = set(df.groupby(["law", *KEY]).size().loc[lambda x: x == len(seeds)].index)
        assert len(done)*len(seeds) == len(df)
    jobs = [(law, k, seeds) for law in LAWS for k in (keys if sys.argv[2] == "train" else needed[law]) if (law, *k) not in done]
    print("Сценарії", len(jobs), flush=True)
    run(jobs, path)


if __name__ == "__main__":
    main()
