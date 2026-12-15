"""Однакова модель третього розділу для двох джерел навчальних даних."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from check_batch import SRC, KEY
from distribution_sim import TARGETS, OUT
from augmentation_control import DEST

CTX = KEY[3:]
RATE = np.array([2000/12,800,1750/12,500/12,1900,100,6200/12,400,0,0])
PARAMS = dict(n_estimators=300,random_state=42,n_jobs=4)


def familiar(df):
    # Перелік задано до перегляду контрольних витрат. Змінюється лише
    # кількість самоскидів. Вагова та дорожні умови охоплюють усю сітку.
    return df[KEY[0]].between(10,13) & df[KEY[1]].eq(2) & df[KEY[2]].eq(2)


def learn(data,grid,label):
    # Фіксуємо ті самі ознаки, два ліси та критерій допустимості.
    # Час і тоннаж прогнозуємо спільно. Ставки застосовуємо після прогнозу.
    assert np.allclose(data[TARGETS].values @ RATE,data.cost_uah,atol=1e-6,rtol=0)
    scaler = StandardScaler()
    rf = RandomForestRegressor(**PARAMS).fit(data[KEY],scaler.fit_transform(data[TARGETS]))
    phys = np.maximum(0,scaler.inverse_transform(rf.predict(grid)))
    clf = RandomForestClassifier(**PARAMS,class_weight="balanced")
    clf.fit(data[KEY],data.minimum_full_day_tons>=4000)
    result = grid.assign(method=label,cost=phys@RATE,hours=phys[:,0],
                         tons=phys[:,-1],eligible=clf.predict(grid))
    return result


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    grid = pd.read_csv(SRC/"grid.csv")[KEY]
    uniform = pd.read_csv(SRC/"physical_runs.csv").query("phase=='training'").rename(
        columns={"trucks":KEY[0],"loaders":KEY[1]})
    uniform = uniform.reset_index(drop=True)
    idx = KEY+["seed"]
    log = pd.read_csv(OUT/"training.csv").query("law=='lognormal'").set_index(idx)
    log = log.loc[pd.MultiIndex.from_frame(uniform[idx])].reset_index()
    history = log[familiar(log)]
    assert len(history)==480 and set(log.seed)==set(range(1000,1010))
    # Відомі сценарії не дублюємо. Відсутні рядки беремо з рівномірної
    # симуляції. Зберігаємо вихідний порядок, щоб не змінювати бутстреп дерев.
    extra = uniform[~familiar(uniform)]
    mixed = pd.concat([history,extra]).sort_index()
    assert len(mixed)==18360 and not mixed.duplicated(idx).any()
    assert mixed[idx].equals(log[idx])
    pred = []
    selected = []
    for name,data in [("history",history),("augmented",mixed)]:
        f = learn(data,grid,name)
        pred.append(f)
        # Порівнюємо обидва способи на тих самих множинах кандидатів.
        # Відокремлюємо вибір без екстраполяції від пошуку на повній сітці.
        for scope,pool in [("familiar",f[familiar(f)]),("all",f)]:
            ok = pool[pool.eligible & (pool.tons>=4000)]
            best = ok.sort_values(["cost",*KEY]).drop_duplicates(CTX)
            assert len(best)==12
            selected.append(best.assign(scope=scope))
            print(name,scope,best.groupby(KEY[:3]).size().to_dict())
    pd.concat(pred).to_csv(DEST/"predictions.csv",index=False)
    pd.concat(selected).to_csv(DEST/"choices.csv",index=False)


if __name__=="__main__":
    main()
