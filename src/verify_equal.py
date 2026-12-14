"""Звіряння навчальних сценаріїв, рішень та спільного контролю."""
import pandas as pd
import numpy as np
from check_batch import SRC, OUT, KEY, controls, keys
from compare_batch import PAIR


def main():
    grid = pd.read_csv(SRC / "grid.csv")
    assert len(keys(grid)) == len(grid) == 1836
    # У кожній із 15 серій повинна бути та сама сітка без повторів.
    for name in ("daily_runs", "physical_runs"):
        data = pd.read_csv(SRC / (name+".csv")).rename(
            columns={"trucks": KEY[0], "loaders": KEY[1]})
        assert len(data) == 27540 and not data.duplicated(KEY+["seed"]).any()
        assert set(data.seed) == set(range(1000,1010)) | set(range(10000,10005))
        expected = keys(grid)
        assert all(keys(block) == expected for _,block in data.groupby("seed"))
    raw = controls()
    pairs = pd.read_csv(OUT / "paired.csv").set_index(PAIR).sort_index()
    assert len(pairs) == 21840 and pairs.index.is_unique
    selected = set()
    for method, file in [("daily","daily"),("batch","choices")]:
        choices = pd.read_csv(OUT / (file+".csv")).sort_values(PAIR)
        assert choices.set_index(PAIR).index.equals(pairs.index)
        selected.update(keys(choices))
        # Для кожного рішення незалежно звіряємо код техніки і середні витрати.
        code = choices[KEY[:3]].astype(int).astype(str).agg("_".join,axis=1)
        assert (code.values == pairs["config_"+method].values).all()
        idx = pd.MultiIndex.from_frame(choices[KEY])
        np.testing.assert_allclose(raw.groupby(KEY).cost.mean().reindex(idx),
                                   pairs["cost_"+method],atol=1e-6,rtol=0)
    assert selected == keys(raw) and len(raw) == 44600
    print("Перевірено 15 серій кожної моделі, 21 840 пар та 44 600 прогонів.")


if __name__ == "__main__":
    main()
