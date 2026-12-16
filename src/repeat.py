"""Окремий запуск повторної серії з фіксованим планом перевірки."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from paper_train import init, fit_split, save, DEST
from paper_score import batch

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true",help="Навчити обидві моделі для 90 вибірок")
    args=parser.parse_args()
    if args.train:
        # Для кожного зерна три частки вкладені. По десять записів сценарію
        # завжди включаємо або вилучаємо разом, як і в першій серії.
        jobs=[(b,s) for s in range(1042,1072) for b in (25,50,75)]
        with ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
            frames=list(pool.map(fit_split,jobs))
        save(pd.concat(frames),"batch_predictions",DEST/"repeat")
    # Під час відбору не використовуємо результатів контрольних прогонів.
    batch(repeat=True)
