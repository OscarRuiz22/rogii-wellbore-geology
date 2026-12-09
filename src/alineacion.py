"""Alineacion de GR contra el typewell (programacion dinamica / Viterbi).

Idea fisica: la señal de rayos gamma del pozo horizontal debe parecerse a la
del typewell evaluada en la posicion geologica (TVT) por la que va el pozo.
Buscamos la trayectoria TVT(MD) que mejor empata las dos señales, con dos
restricciones fisicas:
  1. continuidad: empieza en el ultimo TVT conocido y la capa no salta
     (la pendiente dTVT/dMD esta acotada y se penaliza cambiarla),
  2. calibracion: el GR del pozo y el del typewell pueden diferir por una
     escala y un desplazamiento; se estiman en la zona conocida (donde si
     conocemos TVT), nunca en la zona a predecir.

Solo usa informacion que existe en la prueba: GR de todo el pozo, TVT_input
antes de la zona, y el typewell.
"""
import warnings

import numpy as np
import pandas as pd

from .datos import zona_evaluacion

PARAMS_ALIN = dict(
    paso=5,        # renglones (~ft) por paso de la trayectoria
    rango=120.0,   # ft arriba/abajo del ultimo TVT que se exploran
    dtvt=0.5,      # resolucion de TVT (ft)
    max_salto=2,   # estados (de dtvt) que puede cambiar TVT entre pasos
    lam=0.5,       # penalizacion por cada estado de cambio
    corte=3.0,     # emision truncada: errores > corte*sigma cuestan lo mismo
)


def _typewell_en_rejilla(t, dtvt):
    tw = t.dropna(subset=["TVT", "GR"]).sort_values("TVT").drop_duplicates("TVT")
    g = np.arange(tw["TVT"].min(), tw["TVT"].max() + dtvt, dtvt)
    return g, np.interp(g, tw["TVT"], tw["GR"])


def _calibra(h, i0, g, gr_tw):
    """GR_pozo ~ a + b * GR_typewell(TVT_input) en la zona conocida."""
    tv = h["TVT_input"].iloc[:i0].to_numpy(float)
    y = h["GR"].iloc[:i0].to_numpy(float)
    ok = np.isfinite(tv) & np.isfinite(y) & (tv >= g[0]) & (tv <= g[-1])
    if ok.sum() < 50:
        return 0.0, 1.0, 20.0, 0.0
    x = np.interp(tv[ok], g, gr_tw)
    y = y[ok]
    b, a = np.polyfit(x, y, 1)
    for _ in range(2):                        # recorte de atipicos y reajuste
        r = y - (a + b * x)
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        k = np.abs(r) < 3 * s
        if k.sum() < 30:
            break
        b, a = np.polyfit(x[k], y[k], 1)
    corr = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(corr) or corr < 0.2 or b <= 0:   # calibracion poco fiable
        a, b = float(np.mean(y) - np.mean(x)), 1.0
    r = y - (a + b * x)
    sigma = max(float(1.4826 * np.median(np.abs(r - np.median(r)))), 5.0)
    return float(a), float(b), sigma, corr


def alinea_gr(h, t, **kw):
    """Trayectoria TVT estimada para cada renglon de la zona a predecir.

    Devuelve dict con: tvt (n_eval,), res (n_eval,) residuo normalizado del
    empate a lo largo de la trayectoria, y corr, b, sigma de la calibracion.
    """
    p = {**PARAMS_ALIN, **kw}
    n = len(h)
    i0, ult = zona_evaluacion(h)
    paso, dtvt = p["paso"], p["dtvt"]

    g, gr_tw = _typewell_en_rejilla(t, dtvt)
    a, b, sigma, corr = _calibra(h, i0, g, gr_tw)

    # GR del pozo por bloques de `paso` renglones (mediana, ignora faltantes)
    gr = h["GR"].to_numpy(float)[i0:]
    T = int(np.ceil(len(gr) / paso))
    pad = np.full(T * paso, np.nan)
    pad[: len(gr)] = gr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        y = np.nanmedian(pad.reshape(T, paso), axis=1)

    # rejilla de estados alrededor del ultimo TVT conocido
    R = int(round(p["rango"] / dtvt))
    estados = ult + dtvt * np.arange(-R, R + 1)
    S = len(estados)
    dentro = (estados >= g[0]) & (estados <= g[-1])
    gr_s = np.interp(estados, g, gr_tw)

    c2 = p["corte"] ** 2
    pred = a + b * gr_s                                   # GR esperado por estado
    E = np.clip(((y[:, None] - pred[None, :]) / sigma) ** 2, 0, c2)
    E[np.isnan(y), :] = 0.0                                # sin dato: no informa
    E[:, ~dentro] = c2                                     # fuera del typewell

    # Viterbi: empieza en el ultimo TVT conocido, cambios acotados y penalizados
    INF = 1e12
    W = p["max_salto"]
    shifts = np.arange(-W, W + 1)
    cost = np.full(S, INF)
    cost[R] = 0.0
    ptr = np.zeros((T, S), dtype=np.int8)
    cols = np.arange(S)
    for i in range(T):
        cand = np.full((len(shifts), S), INF)
        for m, d in enumerate(shifts):
            if d >= 0:
                cand[m, d:] = cost[: S - d] + p["lam"] * abs(d)
            else:
                cand[m, : S + d] = cost[-d:] + p["lam"] * abs(d)
        best = cand.argmin(axis=0)
        cost = cand[best, cols] + E[i]
        ptr[i] = best
    k = int(cost.argmin())
    camino = np.zeros(T, dtype=int)
    for i in range(T - 1, -1, -1):
        camino[i] = k
        k = k - shifts[ptr[i, k]]

    tvt_pasos = estados[camino]
    res_pasos = np.where(np.isnan(y), np.nan, np.abs(y - pred[camino]) / sigma)

    # llevar la trayectoria de pasos a cada renglon (anclada en el ultimo punto conocido)
    filas = np.arange(i0, n)
    centros = i0 + paso * np.arange(T) + (paso - 1) / 2
    xp = np.concatenate([[i0 - 1], centros])
    tvt = np.interp(filas, xp, np.concatenate([[ult], tvt_pasos]))
    res = pd.Series(res_pasos).interpolate(limit_direction="both").to_numpy()
    res = np.interp(filas, centros, res) if np.isfinite(res).all() else np.full(len(filas), np.nan)
    return dict(tvt=tvt, res=res, corr=corr, b=b, sigma=sigma)
