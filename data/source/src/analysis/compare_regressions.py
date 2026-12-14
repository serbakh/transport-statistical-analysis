"""Порівняння трьох моделей прогнозування добового тоннажу."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from repeat_daily import KEY, ROOT

OUT = ROOT / "experiments/method_comparison"


def capacity(x):
    # Середні тривалості з digital_twin.py. Затримка рівномірна від нуля
    # до заданого відсотка, отже її середня частка дорівнює d / 200.
    cycle = 3 + 9 + 3 + 21.5 * (1 + x.road_delay_percent / 200) + 13.5 + 20
    fleet = 1290 * x.number_of_trucks / cycle
    loading = 1290 * x.number_of_loaders / 9
    unloading = 1290 * x.unload_points / 13.5
    scale = 1290 / 6
    # Оцінки в рейсах за добу є орієнтовними. Черги та перерви впливають
    # на ланки по-різному. Зовнішнє навантаження вагової залишаємо окремою
    # ознакою, оскільки воно не задає фіксованого скорочення пропускної здатності.
    limit = np.minimum(np.minimum(fleet, loading), np.minimum(unloading, scale))
    return x.assign(nominal_tons=27.5 * limit, excess_load=(fleet-loading).clip(lower=0),
                    excess_unload=(fleet-unloading).clip(lower=0),
                    excess_scale=(fleet-scale).clip(lower=0))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(ROOT / "data/synthetic/scenario_summary.csv")
    x, y = base[KEY], base.total_tons
    rows = []
    # Перший поділ відтворює train_model.py. Наступні два перевіряють
    # перенесення на значення ресурсів, повністю вилучені з навчання.
    splits = {"random": train_test_split(base.index, test_size=.25, random_state=42)}
    for name, mask in [("trucks17_20", x.number_of_trucks > 16),
                       ("unload3", x.unload_points == 3)]:
        splits[name] = base.index[~mask], base.index[mask]
    for name, (train, test) in splits.items():
        # Квадрати та попарні добутки описують взаємодію ресурсів.
        # Масштабування й оцінювання коефіцієнтів виконуються лише на навчальних даних.
        ridge = make_pipeline(PolynomialFeatures(2, include_bias=False),
                              StandardScaler(), Ridge(alpha=1))
        for label, model, features in [
            ("linear", LinearRegression(), x),
            ("capacity_ridge", ridge, capacity(x)),
            ("RF", RandomForestRegressor(n_estimators=300, random_state=42), x),
        ]:
            model.fit(features.loc[train], y.loc[train])
            pred = model.predict(features.loc[test])
            actual = y.loc[test]
            rows.append([name, label, len(train), len(test), mean_absolute_error(actual, pred),
                         root_mean_squared_error(actual, pred), r2_score(actual, pred)])
    pd.DataFrame(rows, columns=["split", "model", "train", "test", "MAE", "RMSE", "R2"]
                 ).to_csv(OUT / "metrics.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
