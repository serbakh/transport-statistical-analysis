"""Основний добовий відбір використовує всі десять навчальних серій."""
import pandas as pd
from check_batch import OUT, KEY
from compare_batch import PAIR
from ten_series import NEW


def main():
    # Перевіряємо однозначність відповідності добових рішень і рішень
    # на всю партію для кожного поділу, плану, запасу, методу й умов.
    daily = pd.read_csv(NEW / "choices.csv")
    batch = pd.read_csv(OUT / "choices.csv")
    assert daily["sample"].eq("ten").all()
    assert len(daily.merge(batch, on=PAIR, validate="1:1")) == len(daily) == len(batch) == 21840
    assert daily[KEY].notna().all().all()
    daily.drop(columns="sample").to_csv(OUT / "daily.csv", index=False)


if __name__ == "__main__":
    main()
