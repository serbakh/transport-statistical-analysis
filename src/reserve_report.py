"""Контроль добового плану за повної сітки десяти навчальних серій."""
import sys
import pandas as pd
from check_batch import SRC, ROOT, KEY, OUT
from ten_series import NEW

sys.path.insert(0, str(SRC.parent / "src/analysis"))
import summarize_daily as report
import plot_style


def main():
    dest = ROOT / "results/reserve"
    dest.mkdir(exist_ok=True)
    # Прогноз і склад ресурсів однакові у п'яти контрольних рядках.
    # Беремо одне рішення, до нього приєднаємо 200 незалежних повторів.
    choices = pd.read_csv(SRC / "daily_series/decisions.csv").query(
        "model == 'ten' and seed == 10000")[KEY + ["plan","margin","forecast"]]
    common = pd.read_csv(OUT / "daily.csv").query(
        "budget == 100 and method == 'RF' and margin in (0,5)")
    assert len(common.merge(choices, on=KEY+["plan","margin"], validate="1:1")) == 48
    pool = pd.concat([pd.read_csv(SRC / "daily_reserve/runs.csv"),
                      pd.read_csv(NEW / "reserve_extra.csv")])
    # У контрольній таблиці кожне поєднання техніки й умов наявне лише раз
    # на seed, навіть якщо його рекомендовано для кількох рівнів запасу.
    runs = pool.merge(choices[KEY].drop_duplicates(), on=KEY, validate="m:1")
    runs.to_csv(dest / "runs.csv", index=False)
    choices.rename(columns={"plan":"target_tons","margin":"margin_pct"}).to_csv(
        dest / "choices.csv", index=False)
    # Перенаправляємо вихідні файли, зберігаючи архів джерел незмінним.
    report.OUT = dest
    plot_style.ROOT = dest
    table = report.summarize()
    assert table.misses.tolist() == pd.read_csv(NEW / "reserve.csv").ten.tolist()
    report.chart(table)
    print(len(runs),len(runs)//200)


if __name__ == "__main__":
    main()
