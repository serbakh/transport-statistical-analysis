"""Заміна розподілів часу в економічній моделі без редагування її файлів."""
import math
import random
import sys
from check_batch import SRC as INPUTS
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
OUT = INPUTS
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
    """За потреби відтворюємо дані за допомогою моделі повної партії."""
    import pandas as pd
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    # Зберігаємо окрему копію. Ключі й початкові значення беремо з джерела.
    output=Path(sys.argv[2]).resolve()
    output.mkdir(exist_ok=True,parents=True)
    for name in ("training","grid_control","history_control"):
        base=pd.read_csv(INPUTS/(name+".csv"))
        jobs=[(law,tuple(map(int,key)),list(g.seed)) for (law,*key),g in
              base.groupby(["law",*KEY],sort=False)]
        target=output/(name+".csv")
        if target.exists():
            raise FileExistsError(target)
        run(jobs,target)


if __name__=="__main__":
    main()
