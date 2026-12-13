"""Повторне навчання для кожного розподілу за тими самими 30 поділами."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from full_batch import select
from distribution_sim import OUT, KEY, LAWS


def main():
    econ = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(econ))
    from src.static_contract_study import cost_from_physical
    grid = pd.read_csv(Path(sys.argv[2]) / "data/synthetic/scenario_summary.csv")[KEY]
    ref = pd.read_csv(econ / "results/conditions_contract_ml_2026_11_07/physical_runs.csv")
    ref = ref[ref.phase == "training"].rename(columns={"trucks": KEY[0], "loaders": KEY[1]})
    # Фіксуємо порядок усіх рядків, включно з повторами. Навіть перестановка
    # тих самих спостережень могла б змінити результати випадкового лісу.
    order = pd.MultiIndex.from_frame(ref[KEY + ["seed"]])
    idx = pd.MultiIndex.from_frame(grid).get_indexer(pd.MultiIndex.from_frame(ref[KEY]))
    assert idx.min() >= 0
    for law in sys.argv[3:] or LAWS:
        assert law in LAWS
        raw = pd.read_csv(OUT / "training.csv", nrows=18360 if law == LAWS[0] else None)
        raw = raw[raw.law == law].set_index(KEY + ["seed"]).loc[order].reset_index()
        assert len(raw) == 18360 and not raw.isna().any().any()
        assert np.allclose(cost_from_physical(raw), raw.cost_uah, rtol=0, atol=1e-6)
        parts = []
        for budget, split in [(100, 0)] + [(b, s) for s in range(42, 72) for b in (25, 50, 75)]:
            path = OUT / f"part_{law}_{budget}_{split}.csv"
            if not path.exists():
                train = grid if budget == 100 else train_test_split(
                    grid, test_size=1-budget/100, random_state=split)[0]
                data = raw[np.isin(idx, train.index)]
                assert len(data) == 10 * len(train)
                # Не змінюємо ні алгоритм, ні гіперпараметри, ні вартісні ставки.
                chosen = select(data, grid, train, budget, split, cost_from_physical, jobs=7)
                assert chosen[KEY].notna().all().all()
                chosen.assign(law=law).to_csv(path, index=False)
            parts.append(path)
            if len(parts) % 10 == 0:
                print(law, len(parts), flush=True)
        pd.concat([pd.read_csv(f) for f in parts]).to_csv(OUT / f"{law}.csv", index=False)


if __name__ == "__main__":
    main()
