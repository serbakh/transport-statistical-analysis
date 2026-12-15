"""Парне порівняння витрат на партію за запасів 2 і 5 % добової моделі."""
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp
from check_batch import ROOT, KEY, controls
from inference import holm

DEST = ROOT / "results/reserve_cost"
CTX = KEY[3:]
PLANS = [3000, 4000]


def paired_costs():
    # Для кожного плану та зовнішніх умов підбираємо ті самі контрольні
    # seed для обох рішень. Не вилучаємо рішення з однаковою технікою.
    choices = pd.read_csv(ROOT / "results/reserve/choices.csv")
    runs = controls()
    ids = ["target_tons", *CTX, "seed"]
    frames = []
    for margin in (2, 5):
        selected = choices[choices.margin_pct == margin].copy()
        assert len(selected) == 24 and not selected.duplicated(ids[:-1]).any()
        selected["config"] = selected[KEY[:3]].astype(str).agg("_".join, axis=1)
        frame = selected.merge(runs, on=KEY, how="left")
        assert len(frame) == 2400 and frame.cost.notna().all()
        frames.append(frame.set_index(ids)[["config", "cost"]].add_suffix(f"_{margin}"))
    pairs = frames[0].join(frames[1], how="outer", validate="1:1")
    assert len(pairs) == 2400 and not pairs.isna().any().any()
    pairs["delta"] = pairs.cost_5 - pairs.cost_2
    assert pairs.loc[pairs.config_2 == pairs.config_5, "delta"].eq(0).all()
    return pairs.reset_index()


def main():
    pairs = paired_costs()
    # Різні умови можуть мати спільні випадкові впливи за одного seed.
    # Спершу усереднюємо за 12 фіксованими умовами в межах кожного seed.
    # Для спільної оцінки обидва плани отримують однакову вагу.
    by_seed = pairs.groupby(["seed", "target_tons"]).delta.mean().unstack()
    assert by_seed.shape == (100, 2) and by_seed.notna().all().all()
    by_seed["equal"] = by_seed[PLANS].mean(axis=1)
    detail = pairs.groupby(["target_tons", *CTX, "config_2", "config_5"],
                           as_index=False)[["cost_2", "cost_5", "delta"]].mean()
    assert len(detail) == 24
    # Двобічний парний t-критерій еквівалентний перевірці середнього
    # парних різниць проти нуля. Межі Бонферроні охоплюють усі три оцінки.
    rows = []
    for plan, x in by_seed.items():
        sample = pairs if plan == "equal" else pairs[pairs.target_tons == plan]
        test = ttest_1samp(x, 0)
        half = t.ppf(1 - .05/(2*3), len(x)-1) * x.sem()
        assert np.isclose(x.mean(), sample.delta.mean())
        rows.append(dict(plan=plan, seeds=len(x), cost_2=sample.cost_2.mean(),
                         cost_5=sample.cost_5.mean(), delta=x.mean(), se=x.sem(),
                         low95_sim=x.mean()-half, high95_sim=x.mean()+half,
                         t=test.statistic, df=len(x)-1, p=test.pvalue))
    result = pd.DataFrame(rows)
    result["p_holm"] = holm(result.p)
    # Перевірка чутливості до ваги зовнішніх умов. Вилучаємо по одному
    # поєднанню одночасно для обох планів. Нових симуляцій не проводимо.
    means = detail.pivot(index=CTX, columns="target_tons", values="delta")
    means["equal"] = means[PLANS].mean(axis=1)
    omitted = (means.sum()-means)/11
    DEST.mkdir(exist_ok=True)
    detail.to_csv(DEST / "conditions.csv", index=False)
    by_seed.to_csv(DEST / "seed_differences.csv")
    omitted.to_csv(DEST / "omit_condition.csv")
    result.to_csv(DEST / "summary.csv", index=False)
    print(result.to_string(index=False))
    print(omitted.agg(["min", "max"]))


if __name__ == "__main__":
    main()
