"""Звіряння основного аналізу з незалежно обчисленими парними результатами."""
import numpy as np
import pandas as pd
from check_batch import OUT, KEY
from compare_batch import PAIR
from ten_series import NEW


def main():
    # Ідентифікатор порівняння включає поділ та обидва зовнішні чинники.
    # У таблиці чутливості config_daily означає архівне рішення, config означає нове.
    base = pd.read_csv(OUT / "paired.csv").set_index(PAIR).sort_index()
    test = pd.read_csv(NEW / "paired.csv").set_index(PAIR).sort_index()
    assert base.index.is_unique and base.index.equals(test.index) and len(base) == 21840
    for a,b in [("config_daily","config"),("config_batch","config_batch")]:
        assert base[a].equals(test[b])
    for a,b in [("cost_daily","cost_ten"),("failures_daily","failures_ten"),
                ("cost_batch","cost_batch"),("saving","gap")]:
        np.testing.assert_allclose(base[a], test[b], rtol=0, atol=1e-6)
    # Рахуємо конфігурації разом з умовами, незалежно від повторності вибору.
    def unique(col):
        return set(zip(base[col], *[base.index.get_level_values(k) for k in KEY[3:]]))
    daily, batch = unique("config_daily"), unique("config_batch")
    assert (len(daily),len(batch),len(daily | batch)) == (399,192,446)
    print("Перевірено 21 840 пар. Контрольні конфігурації",len(daily | batch))


if __name__ == "__main__":
    main()
