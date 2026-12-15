"""Двобічний критерій знаків та послідовна поправка Голма."""
import numpy as np
from scipy.stats import binomtest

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
