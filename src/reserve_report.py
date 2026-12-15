"""Контроль добового плану за повної сітки десяти навчальних серій."""
import sys
import pandas as pd
from check_batch import SRC, ROOT, KEY, OUT

sys.path.insert(0, str(SRC / "src/analysis"))
import summarize_daily as report
import plot_style


def main():
    dest = ROOT / "results/reserve"
    dest.mkdir(exist_ok=True)
    # Уніфікуємо назви стовпців, щоб зіставити рекомендації двох розрахунків.
    choices = pd.read_csv(dest / "choices.csv").rename(
        columns={"target_tons":"plan","margin_pct":"margin"})
    # За повної сітки спільними є два запаси (0 і 5 %). Для кожного з двох
    # планів перевіряємо 12 поєднань зовнішніх умов, разом 48 рекомендацій.
    common = pd.read_csv(OUT / "daily.csv").query(
        "budget == 100 and method == 'RF' and margin in (0,5)")
    assert len(common.merge(choices, on=KEY+["plan","margin"], validate="1:1")) == 48
    # Один склад техніки за тих самих умов може відповідати кільком рівням
    # запасу. Для кожного з 50 різних сценаріїв маємо 200 контрольних прогонів.
    runs = pd.read_csv(dest / "runs.csv")
    assert len(runs) == 10000 and len(runs[KEY].drop_duplicates()) == 50
    # Зберігаємо таблицю та рисунок у каталозі поточного експерименту.
    report.OUT = dest
    plot_style.ROOT = dest
    table = report.summarize()
    # Для кожної пари «план і запас» оцінюємо 12 умов по 200 прогонів.
    assert table.evaluations.eq(2400).all()
    report.chart(table)
    print(len(runs),len(runs)//200)


if __name__ == "__main__":
    main()
