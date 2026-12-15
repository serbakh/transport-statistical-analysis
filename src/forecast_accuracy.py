"""Окремий аналіз точності на п'яти серіях, відкладених до навчання."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from check_batch import KEY, ROOT, SRC

OUT = ROOT / "results/accuracy"
# Порядок виходів оригінального багатовихідного лісу (40dfd5b).
TARGETS = "loading_hours trips truck_hours loader_hours loader_active_hours scale_hours feeder_hours feeder_active_hours first_day_tons minimum_full_day_tons".split()
# Витрати обчислюємо після прогнозування за ставками з формули (5).
RATE = np.array([2000/12,800,1750/12,500/12,1900,100,6200/12,400,0,0])
PARAMS = dict(n_estimators=300, random_state=42, n_jobs=1)


def prepare():
    global grid, datasets, saved
    grid = pd.read_csv(SRC / "grid.csv")[KEY]
    assert len(grid)==1836 and not grid.duplicated().any()
    index = pd.MultiIndex.from_frame(grid)
    datasets, saved = [], []
    for filename, choice in [("daily_runs","daily"),("physical_runs","choices")]:
        df = pd.read_csv(SRC / (filename+".csv")).rename(columns={"trucks":KEY[0],"loaders":KEY[1]})
        # Один номер відповідає одному сценарію незалежно від номера прогону.
        df["idx"] = index.get_indexer(pd.MultiIndex.from_frame(df[KEY]))
        assert df.idx.min()>=0 and not df.duplicated(["idx","seed"]).any()
        train = df[df.seed.between(1000,1009)]
        test = df[df.seed.between(10000,10004)]
        assert len(train)==18360 and len(test)==9180
        if choice=="choices":
            assert np.allclose(df[TARGETS].values @ RATE,df.cost_uah,rtol=0,atol=1e-6)
        datasets.append((train,test))
        # Збережені рекомендації потрібні лише для перевірки відтворюваності.
        ref = pd.read_csv(ROOT/"results/full_batch"/(choice+".csv")).query("method=='RF'").copy()
        ref["idx"] = index.get_indexer(pd.MultiIndex.from_frame(ref[KEY]))
        saved.append(ref)


def evaluate(job):
    budget, split = job
    # Поділ відтворюємо до відбору рядків. Усі десять повторів залишаються разом.
    ids = grid.index if budget==100 else train_test_split(
        grid, test_size=1-budget/100, random_state=split)[0].index
    rows = []
    for k,(train,test) in enumerate(datasets):
        sample = train[train.idx.isin(ids)]
        assert len(sample)==len(ids)*10
        model = RandomForestRegressor(**PARAMS)
        if k==0:
            pred = model.fit(sample[KEY],sample.total_tons).predict(grid)[:,None]
            names = ["total_tons"]
        else:
            # Стандартизацію оцінюємо винятково за навчальними спостереженнями.
            scaler = StandardScaler()
            model.fit(sample[KEY],scaler.fit_transform(sample[TARGETS]))
            pred = np.maximum(0,scaler.inverse_transform(model.predict(grid)))
            pred = np.column_stack([pred,pred @ RATE])
            names = TARGETS+["cost_uah"]
        del model
        ref = saved[k]
        ref = ref[(ref.budget==budget)&(ref.split==split)]
        assert len(ref)==120 and ref.idx.min()>=0
        err = abs(pred[ref.idx,names.index("minimum_full_day_tons") if k else 0]-ref.tons).max()
        if k:
            assert np.allclose(pred[ref.idx,-1],ref.cost_est,atol=1e-5,rtol=0)
        assert err<1e-6,(job,k,err)
        # Добова модель в експерименті прогнозує тільки тоннаж.
        # Для партії окремо відтворюємо два класифікатори виконання норми.
        labels = {}
        if k:
            for plan in (3000,4000):
                clf = RandomForestClassifier(**PARAMS,class_weight="balanced")
                clf.fit(sample[KEY],sample.minimum_full_day_tons>=plan)
                labels[plan] = clf.predict(grid)
                del clf
        # Фіксована контрольна сітка дозволяє порівнювати обсяги на тих самих
        # прогонах. Додаткова перевірка обмежена невідомими сценаріями.
        for scope,sub in [("all",test),("unseen",test[~test.idx.isin(ids)])]:
            if sub.empty:
                continue
            row = dict(budget=budget,split=split,scope=scope,n=len(sub),train_n=len(sample))
            y = sub[names].to_numpy()
            diff = pred[sub.idx]-y
            # За сталої кількості рейсів у контролі R² не визначено.
            # Для цього показника зберігаємо MAE, а поле R² лишаємо порожнім.
            denom = ((y-y.mean(0))**2).sum(0)
            scores = 1-np.divide((diff**2).sum(0),denom,
                                 out=np.full(len(names),np.nan),where=denom>0)
            for name,mae,r2 in zip(names,abs(diff).mean(0),scores):
                rows.append(dict(**row,target=name,mae=mae,r2=r2))
            for plan,guess in labels.items():
                actual = sub.minimum_full_day_tons.to_numpy()>=plan
                correct = guess[sub.idx]==actual
                rows.append(dict(**row,target=f"plan_{plan}",accuracy=correct.mean(),
                    balanced_accuracy=(correct[actual].mean()+correct[~actual].mean())/2))
    return rows


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    jobs = [(100,0)]+[(b,s) for s in range(42,72) for b in (25,50,75)]
    # Розпаралелюємо поділи, зберігаючи фіксовану послідовність дерев.
    with ProcessPoolExecutor(max_workers=8,initializer=prepare) as pool:
        parts=[]
        for i,part in enumerate(pool.map(evaluate,jobs),1):
            parts.extend(part)
            if i%10==0 or i==1:
                print(i,flush=True)
    df=pd.DataFrame(parts)
    df.to_csv(OUT/"splits.csv",index=False)
    # Зведення усереднює метрики окремих поділів, а не самі прогнози.
    summary=df.groupby(["scope","budget","target","n","train_n"])[["mae","r2","accuracy","balanced_accuracy"]].mean()
    summary.to_csv(OUT/"summary.csv")
    print("OK",len(df))

