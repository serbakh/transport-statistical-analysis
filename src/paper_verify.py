"""Звіряння з початковими даними та підготовка таблиць для статті."""
import pandas as pd
import numpy as np
from paper_train import ROOT, KEY, CTX, DEST, save
from paper_score import read, SOURCE


def main():
    # Контролюємо повноту поділів, унікальність рекомендацій і знаменники.
    choices=read("batch_choices")
    assert len(choices)==1104 and not choices.duplicated(["method","budget","split",*CTX]).any()
    daily=read("daily_summary")
    assert len(daily)==12 and daily.runs.eq(2400).all()
    b=read("batch_summary")
    assert b.budget.tolist()==[25,50,75,100] and b.splits.tolist()==[30,30,30,1]
    assert b.iloc[-1].same==12 and abs(b.iloc[-1].delta)<1e-6
    assert np.allclose(b.rf_cost-b.direct_cost,b.delta,atol=1e-5)
    assert np.allclose(b.failed_runs/b.evaluations*100,b.fail_pct)
    assert b.iloc[:3].p_holm.between(0,1).all()
    by=choices.groupby(["method","budget",*CTX],as_index=False).agg(
        failures=("failures","sum"),n=("failures","size"),mean_cost=("actual_cost","mean"))
    save(by.assign(evaluations=100*by.n,fail_pct=by.failures/by.n),"conditions")
    a=read("accuracy").query("scope=='all'")
    save(a[["budget","tons_mae","hours_mae","cost_mae","accuracy"]].merge(
        b[["budget","rf_cost","delta","same","recommendations","risk","fail_pct"]],on="budget"),
        "batch_overview")
    # Після доповнення порівнюємо саме конфігурації, а не тільки середню ціну.
    d=read("history_choices")
    assert len(d)==144
    for scope,grp in d.groupby("scope"):
        tested=grp[grp.method!="history"] if scope=="all" else grp
        assert len(tested[KEY].drop_duplicates())==12
    # Для графічного порівняння законів використовуємо лише нові
    # конфігурації. Формуємо первинні координати для рисунків 5 і 6.
    test=pd.read_csv(SOURCE/"grid_control.csv")
    pred=read("history_predictions")
    from paper_train import familiar
    assert len(read("history")[KEY[:3]].drop_duplicates())==16
    assert len(test[familiar(test)])==1920
    new=test[~familiar(test)]
    means=new.groupby(KEY,as_index=False).minimum_full_day_tons.mean()
    points=means.merge(pred[KEY+["method","tons"]],on=KEY,validate="1:m")
    assert len(points)==1644*4
    save(points,"scatter")
    joined=new.merge(pred[KEY+["method","cost"]],on=KEY)
    joined["ae"]=(joined.cost_uah-joined.cost).abs()
    region=joined.groupby(["method",*CTX],as_index=False).ae.mean()
    save(region,"history_by_condition")
    print("OK",len(choices),len(d),len(points))


if __name__=="__main__":
    main()
