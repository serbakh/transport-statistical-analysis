"""Повторне навчання моделей для нової редакції статті. Вихідні CSV не змінюємо."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from check_batch import ROOT, SRC, KEY
from augmentation_fit import learn, PARAMS, CTX, RATE, TARGETS

DEST = ROOT / "paper" / "data"
GRID = pd.read_csv(SRC/"grid.csv")[KEY]
IDX = KEY+["seed"]
PARAMS["n_jobs"] = 1


def save(frame, name):
    DEST.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DEST/(name+".csv"),index=False,float_format="%.12g",lineterminator="\n")


def physical():
    df = pd.read_csv(SRC/"physical_runs.csv").rename(columns={"trucks":KEY[0],"loaders":KEY[1]})
    assert not df.duplicated(IDX).any() and len(df)==27540
    assert np.allclose(df[TARGETS].values @ RATE,df.cost_uah,rtol=0,atol=1e-6)
    train = df[df.seed.between(1000,1009)].reset_index(drop=True)
    test = df[df.seed.between(10000,10004)].reset_index(drop=True)
    assert len(train)==18360 and len(test)==9180
    return train,test


def daily():
    # Окрема добова задача. Критерій послідовно мінімізує кількість
    # самоскидів, навантажувачів і точок розвантаження. Цін тут немає.
    runs = pd.read_csv(SRC/"daily_runs.csv").query("1000<=seed<=1009")
    assert len(runs)==18360 and not runs.duplicated(IDX).any()
    rf = RandomForestRegressor(**PARAMS).fit(runs[KEY],runs.total_tons)
    grid = GRID.assign(forecast=rf.predict(GRID))
    ctrl = pd.read_csv(ROOT/"results/reserve/runs.csv")
    assert not ctrl.duplicated(IDX).any() and len(ctrl)==10000
    rows = []
    for plan in (3000,4000):
        for margin in range(6):
            ok = grid[grid.forecast>=plan*(100+margin)/100]
            best = ok.sort_values(KEY).drop_duplicates(CTX)
            sample = best.merge(ctrl,on=KEY,validate="1:m")
            assert len(best)==12 and len(sample)==2400
            rates = sample.assign(miss=sample.total_tons<plan).groupby(KEY).miss.agg(["sum","size"])
            assert rates["size"].eq(200).all()
            rows.append(best.merge(rates.reset_index(),on=KEY).assign(plan=plan,margin=margin))
    detail = pd.concat(rows).rename(columns={"sum":"misses","size":"runs"})
    assert len(detail[KEY].drop_duplicates())==50
    save(detail,"daily_choices")
    summary = detail.groupby(["plan","margin"],as_index=False).agg(
        misses=("misses","sum"),runs=("runs","sum"),worst=("misses","max"))
    save(summary.assign(miss_pct=100*summary.misses/summary.runs,
                        worst_pct=summary.worst/2),"daily_summary")


def init():
    global TRAIN
    TRAIN,_ = physical()


def fit_split(job):
    budget,split = job
    # Вкладені підвибірки за спільним зерном. Десять повторів
    # сценарію зберігаємо разом і не перемішуємо порядок прогонів.
    ids = GRID.index if budget==100 else train_test_split(
        GRID,test_size=1-budget/100,random_state=split)[0].index
    idx = pd.MultiIndex.from_frame(GRID).get_indexer(pd.MultiIndex.from_frame(TRAIN[KEY]))
    sample = TRAIN[np.isin(idx,ids)]
    assert len(sample)==10*len(ids)
    frame = learn(sample,GRID,"RF")
    return frame.assign(budget=budget,split=split,known=GRID.index.isin(ids))


def familiar(df):
    # До історії входять усі 4 × 2 × 2 поєднання техніки.
    # Однакове правило діє для навчання, контролю та побудови графіків.
    return (df[KEY[0]].between(10,13) & df[KEY[1]].isin([2,3])
            & df[KEY[2]].isin([2,3]))


def history():
    # Умовна історія має незмінний логнормальний розподіл. Доповнюємо
    # її лише відсутніми сценаріями за однією з трьох гіпотез щодо часу.
    uniform,_ = physical()
    laws = pd.read_csv(ROOT/"results/distributions/training.csv")
    def align(law):
        sub = laws[laws.law==law].set_index(IDX)
        return sub.loc[pd.MultiIndex.from_frame(uniform[IDX])].reset_index()
    log = align("lognormal")
    known = log[familiar(log)]
    assert len(known)==1920 and known.groupby(KEY).size().eq(10).all()
    save(known,"history")
    forecasts = [learn(known,GRID,"history")]
    for law,df in [("uniform",uniform),("triangular",align("triangular")),("lognormal",log)]:
        mixed = pd.concat([known,df[~familiar(df)]]).sort_index()
        assert mixed[IDX].equals(log[IDX])
        forecasts.append(learn(mixed,GRID,law))
    save(pd.concat(forecasts),"history_predictions")


if __name__=="__main__":
    assert len(GRID)==1836 and not GRID.duplicated().any()
    daily()
    print("daily OK",flush=True)
    jobs = [(100,0)]+[(b,s) for s in range(42,72) for b in (25,50,75)]
    with ProcessPoolExecutor(max_workers=7,initializer=init) as pool:
        predictions=[]
        for i,frame in enumerate(pool.map(fit_split,jobs),1):
            predictions.append(frame)
            if i%15==0:
                print(i,flush=True)
    save(pd.concat(predictions),"batch_predictions")
    history()
    print("training OK")
