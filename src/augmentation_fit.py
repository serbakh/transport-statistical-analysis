"""Однакова модель третього розділу для двох джерел навчальних даних."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from check_batch import KEY
from distribution_sim import TARGETS
CTX = KEY[3:]
RATE = np.array([2000/12,800,1750/12,500/12,1900,100,6200/12,400,0,0])
PARAMS = dict(n_estimators=300,random_state=42,n_jobs=4)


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
