"""Перевірка незмінності базового симулятора та моментів тривалостей."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from distribution_sim import LAWS, KEY, OUT, TARGETS, worker, Stream


def main():
    econ = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(econ))
    ref = pd.read_csv(econ / "results/conditions_contract_ml_2026_11_07/physical_runs.csv")
    # Для кожної пари зовнішніх умов повторюємо рівно один навчальний
    # прогін у базовому режимі через той самий адаптер, що в експерименті.
    sample = ref.query("phase == 'training' and seed == 1000 and trucks == 10 "
                       "and loaders == 2 and unload_points == 2")
    assert len(sample) == 12
    for _, r in sample.iterrows():
        key = (10, 2, 2, int(r.external_scale_load), int(r.road_delay_percent))
        result = worker(("uniform", key, [1000]))[0]
        np.testing.assert_allclose(result[7:], r[TARGETS+["cost_uah"]].to_numpy(float),
                                   atol=1e-6, rtol=0)

    # Детермінована сітка квантилів дає змогу перевірити вплив округлення
    # без додаткової похибки випадкової вибірки. Оцінюємо саме базовий час
    # руху до застосування незміненого коефіцієнта дорожньої затримки.
    rows = []
    n = 100000
    for a, b, op in [(8, 10, "load"), (18, 25, "road"), (12, 15, "unload")]:
        for law in ("uniform", *LAWS):
            s = Stream(42)
            s.law = law
            s.random = iter((np.arange(n)+.5)/n).__next__
            x = np.array([s.uniform(a, b) for _ in range(n)])
            assert abs(x.mean()-(a+b)/2) < .0001
            assert abs(x.var()-(b-a)**2/12) < .001
            y = np.array([round(float(item), 1) for item in x])
            rows.append([op, law, x.mean(), x.std(), y.mean(), y.std(),
                         *np.quantile(y, [.01, .5, .99]), ((y<a) | (y>b)).mean()])
    pd.DataFrame(rows, columns=["operation", "law", "mean", "sd", "rounded_mean",
                                "rounded_sd", "p01", "median", "p99", "outside_share"]
                 ).to_csv(OUT / "moments.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
