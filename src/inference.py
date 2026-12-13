"""Парні порівняння для суднової партії з перехресним бутстрепом."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from check_batch import OUT, KEY, prior

DEST = OUT.parent / "inference"
B = 50000
GROUP = ["budget", "plan", "margin"]
INDEX = GROUP + ["split", *KEY[3:]]


def holm(p):
    # Поправка для всього набору перевірок, зокрема залежних.
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    return np.minimum(adjusted[np.argsort(order)], 1)


def sign(x):
    # Перевіряємо однакову ймовірність додатного та від’ємного напряму
    # серед поділів без нічиїх. Це не перевірка рівності середніх.
    pos, neg = int((x > 0).sum()), int((x < 0).sum())
    return pos, neg, binomtest(pos, pos + neg).pvalue if pos + neg else 1.


def matrices():
    # Одне перевезення партії ідентифіковано складом, умовами та зерном.
    raw = pd.concat([prior(), pd.read_csv(OUT / "additional_runs.csv"),
                     pd.read_csv(OUT / "daily_runs.csv")]).drop_duplicates()
    assert not raw.duplicated(KEY + ["seed"]).any()
    controls = raw.pivot(index=KEY, columns="seed", values=["cost", "minimum"])
    assert controls.notna().all().all() and controls.shape[1] == 200
    data = {}
    for method, name in [("RF", "choices"), ("direct", "choices"), ("daily", "daily")]:
        frame = pd.read_csv(OUT / (name + ".csv"))
        frame = frame[frame.method == ("RF" if method == "daily" else method)].sort_values(INDEX)
        assert not frame.duplicated(INDEX).any()
        for group, block in frame.groupby(GROUP):
            # Усі 12 фіксованих умов мають однакову вагу. Порівнюємо ті самі
            # поділи і ті самі зерна для всіх методів і всіх рівнів запасу.
            assert block.groupby("split").size().eq(12).all()
            if group[0] < 100:
                assert list(block.split.unique()) == list(range(42, 72))
            c = controls.reindex(pd.MultiIndex.from_frame(block[KEY]))
            assert c.notna().all().all()
            cost = c.cost.to_numpy().reshape(-1, 12, 100).mean(axis=1)
            fail = (c.minimum.to_numpy() < group[1]).reshape(-1, 12, 100)
            data[method, group] = cost, fail
    return data


def main():
    data = matrices()
    rng = np.random.default_rng(20261214)
    # Два незалежні набори ваг. Кожна репліка зберігає перехресну
    # структуру 30 поділів × 100 зерен. Спільні ваги зберігають парність
    # також для різниці ефектів між вкладеними вибірками.
    def weights(n):
        return rng.multinomial(n, np.full(n, 1/n), size=B) / n

    w, v = weights(30), weights(100)
    results, reliability, boot = [], [], []
    ref = pd.read_csv(OUT / "within_batch.csv").set_index(GROUP)
    for g in sorted(ref.index):
        budget, plan, margin = g
        rf, failures = data["RF", g]
        direct, other = data["direct", g]
        delta = direct - rf
        assert abs(delta.mean() - ref.loc[g, "saving"]) < 1e-5
        # За повної сітки маємо один фіксований набір, тож оцінку
        # мінливості між поділами для нього не формуємо.
        if budget == 100:
            assert np.allclose(delta, 0) and np.array_equal(failures, other)
            continue
        tests = {"direct_minus_RF": delta, "daily_RF_minus_batch_RF": data["daily", g][0] - rf}
        if budget < 75:
            h = (budget + 25, plan, margin)
            tests["saving_minus_next_budget"] = delta - (data["direct", h][0] - data["RF", h][0])
        for label, x in tests.items():
            # Матриця розміром 30 × 100 містить парні різниці у гривнях.
            # Розрахунок блоками обмежує використання оперативної пам’яті.
            reps = np.concatenate([((w[i:i+2000] @ x) * v[i:i+2000]).sum(axis=1)
                                   for i in range(0, B, 2000)])
            boot.append(reps)
            pos, neg, p = sign(x.mean(axis=1))
            results.append([*g, label, x.mean(), pos, neg, p])
        # За фіксованих 100 прогонів порівнюємо кількість рішень із хоча б
        # одним порушенням серед 12 умов. Нулі не трактуємо як доказ рівності.
        a = failures.any(axis=2).sum(axis=1)
        b = other.any(axis=2).sum(axis=1)
        reliability.append([*g, "RF_vs_direct", a.sum(), b.sum(), *sign(a-b)])
        # Для того самого поділу порівнюємо кількість ненадійних рішень
        # при нульовому запасі та при кожному додатному рівні запасу RF.
        if margin:
            base = data["RF", (budget, plan, 0)][1].any(axis=2).sum(axis=1)
            reliability.append([*g, "RF_zero_vs_margin", base.sum(), a.sum(), *sign(base-a)])

    table = pd.DataFrame(results, columns=GROUP + ["contrast", "mean_uah", "positive", "negative", "p_sign"])
    table["holm_sign"] = holm(table.p_sign)
    # Для кожної репліки беремо найбільше абсолютне стандартизоване
    # відхилення серед усіх 80 порівнянь. Його квантиль дає спільну межу.
    z = np.asarray(boot)
    se = z.std(axis=1, ddof=1)
    assert (se > 0).all()
    center = table.mean_uah.to_numpy()
    maxima = np.max(np.abs((z-center[:, None])/se[:, None]), axis=0)
    critical = np.quantile(maxima, .95)
    table["lower_sim95"] = center - critical*se
    table["upper_sim95"] = center + critical*se
    table["p_adjusted"] = [(1 + (maxima >= abs(t)).sum())/(B+1) for t in center/se]
    table["significant"] = (table.lower_sim95 > 0) | (table.upper_sim95 < 0)
    risk = pd.DataFrame(reliability, columns=GROUP + ["contrast", "risk_A", "risk_B",
                                                     "A_worse", "A_better", "p_sign"])
    risk["holm_sign"] = holm(risk.p_sign)
    DEST.mkdir(exist_ok=True)
    table.to_csv(DEST / "cost.csv", index=False, float_format="%.10g")
    risk.to_csv(DEST / "reliability.csv", index=False, float_format="%.10g")
    print(critical, table.groupby("contrast").significant.sum(), risk.holm_sign.min())


if __name__ == "__main__":
    main()
