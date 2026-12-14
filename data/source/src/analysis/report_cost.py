"""Порівняння витрат за однакових планів, умов та контрольних зерен."""
import pandas as pd
from repeated_cost import OUT, PAIR, KEY, REPS


def main():
    choices = pd.read_csv(OUT / "choices.csv")
    raw = pd.read_csv(OUT / "runs.csv")
    # Спільна конфігурація має один набір контрольних результатів незалежно
    # від частоти її вибору. Кожен поділ і кожна пара умов мають однакову вагу.
    data = choices.merge(raw, on=KEY)
    assert len(data) == len(choices) * REPS
    data["fail"] = data.minimum < data.plan
    data["first_fail"] = data["first"] < data.plan
    data["config"] = data[KEY[:3]].astype(str).agg("_".join, axis=1)
    agg = data.groupby(PAIR + ["method"]).agg(
        config=("config", "first"), unseen=("unseen", "first"), cost=("cost", "mean"),
        hours=("hours", "mean"), failures=("fail", "sum"), first_fail=("first_fail", "sum"))
    pairs = agg.unstack("method")
    pairs.columns = ["_".join(c) for c in pairs.columns]
    pairs = pairs.reset_index()
    # Додатна різниця відповідає меншим витратам за рекомендацією RF.
    pairs["saving"] = pairs.cost_direct - pairs.cost_RF
    pairs["same"] = pairs.config_direct == pairs.config_RF
    assert (pairs.loc[pairs.same, "saving"] == 0).all()
    pairs["cheaper"] = pairs.saving > 0
    pairs["dearer"] = pairs.saving < 0
    pairs.to_csv(OUT / "pairs.csv", index=False)
    for fields, name in [(["split", "plan"], "by_split"), (["plan"], "summary"),
                         (["plan", *KEY[3:]], "conditions")]:
        report = pairs.groupby(fields).agg(
            cases=("same", "size"), same=("same", "sum"), unseen=("unseen_RF", "sum"),
            cheaper=("cheaper", "sum"), dearer=("dearer", "sum"),
            direct=("cost_direct", "mean"), RF=("cost_RF", "mean"), saving=("saving", "mean"),
            hours_direct=("hours_direct", "mean"), hours_RF=("hours_RF", "mean"),
            failures_direct=("failures_direct", "sum"), failures_RF=("failures_RF", "sum"),
            first_direct=("first_fail_direct", "sum"), first_RF=("first_fail_RF", "sum"))
        report["saving_pct"] = 100 * report.saving / report.direct
        report.to_csv(OUT / (name + ".csv"), float_format="%.6f")
    print(pd.read_csv(OUT / "summary.csv").to_string(index=False))
    for plan, group in pd.read_csv(OUT / "by_split.csv").groupby("plan"):
        print(plan, (group.saving > 0).sum(), group.saving.min(), group.saving.max())


if __name__ == "__main__":
    main()
