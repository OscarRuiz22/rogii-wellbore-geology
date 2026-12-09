"""Validacion por pozo: ningun pozo aparece a la vez en entrenamiento y validacion.

Por que: en la prueba todos los pozos son nuevos. Si mezclamos renglones del
mismo pozo entre entrenamiento y validacion, el modelo "reconoce" el pozo y la
puntuacion sale demasiado buena (fuga de informacion).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from .datos import rmse

SEMILLA = 0

PARAMS_BASE = dict(
    n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=100,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    random_state=SEMILLA, n_jobs=-1, verbose=-1,
)


def asigna_folds(pozos, k=5, semilla=SEMILLA):
    """Diccionario pozo -> fold (0..k-1), repartiendo los pozos al azar."""
    pozos = np.array(sorted(pozos))
    orden = np.random.default_rng(semilla).permutation(len(pozos))
    return {pozos[o]: i % k for i, o in enumerate(orden)}


def valida_lgbm(tabla, columnas, params=None, k=5, semilla=SEMILLA):
    """Validacion cruzada por pozo. Devuelve (rmse_global, rmse_por_fold, pred_delta)."""
    params = {**PARAMS_BASE, **(params or {})}
    fold = tabla["pozo"].map(asigna_folds(tabla["pozo"].unique(), k, semilla)).to_numpy()
    pred = np.zeros(len(tabla))
    por_fold = []
    for f in range(k):
        tr, va = fold != f, fold == f
        m = lgb.LGBMRegressor(**params)
        m.fit(tabla.loc[tr, columnas], tabla.loc[tr, "delta"])
        pred[va] = m.predict(tabla.loc[va, columnas])
        por_fold.append(rmse(pred[va] - tabla.loc[va, "delta"]))
    return rmse(pred - tabla["delta"]), por_fold, pred
