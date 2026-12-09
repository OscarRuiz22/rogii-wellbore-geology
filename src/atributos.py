"""Atributos por renglon de la zona de evaluacion.

Regla de oro: solo se usa informacion que tambien existe en la prueba:
  - TVT_input (TVT conocido ANTES de la zona de evaluacion),
  - MD, X, Y, Z y GR de todo el pozo (tambien en la zona a predecir),
  - el typewell.
Nunca se usa TVT dentro de la zona de evaluacion ni las columnas ANCC...BUDA.

El objetivo que se aprende es la correccion  delta = TVT - ultimo_TVT_conocido.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .alineacion import alinea_gr
from .datos import RAIZ, carga_pozo, lista_pozos, zona_evaluacion

VENTANA_PEND = 200   # renglones (~ft) para medir pendientes en la zona conocida


def atributos_pozo(h, t, pozo, paso=1, params_alin=None):
    """DataFrame con un renglon cada `paso` renglones de la zona a predecir.

    Si `params_alin` no es None, agrega los atributos de alineacion GR-typewell
    (src/alineacion.py); {} usa los parametros por defecto.
    """
    n = len(h)
    i0, ult = zona_evaluacion(h)
    md, z, x, y = (h[c].to_numpy(float) for c in ("MD", "X", "Y", "Z"))
    gr = h["GR"]
    idx = np.arange(i0, n, paso)

    # pendientes en la ultima parte conocida
    j = max(i0 - 1 - VENTANA_PEND, 0)
    dmd_k = md[i0 - 1] - md[j]
    inc_k = (z[i0 - 1] - z[j]) / dmd_k if dmd_k > 0 else 0.0
    tvt_k = h["TVT_input"].to_numpy(float)
    pend_tvt_k = (tvt_k[i0 - 1] - tvt_k[j]) / dmd_k if dmd_k > 0 else 0.0

    # inclinacion local (centrada, ~50 ft) usando Z y MD de todo el pozo
    zs = pd.Series(z)
    ms = pd.Series(md)
    inc_loc = ((zs.shift(-25) - zs.shift(25)) / (ms.shift(-25) - ms.shift(25))).to_numpy()

    # GR suavizado a varias escalas y fraccion de faltantes en ventana
    gr_s51 = gr.rolling(51, center=True, min_periods=5).median().to_numpy()
    gr_s301 = gr.rolling(301, center=True, min_periods=20).mean().to_numpy()
    gr_nan_v = gr.isna().astype(float).rolling(101, center=True, min_periods=1).mean().to_numpy()
    gr_conocido = gr.iloc[:i0]
    gr_med_k, gr_std_k = gr_conocido.mean(), gr_conocido.std()

    # typewell
    tw = t.dropna(subset=["TVT", "GR"]).sort_values("TVT")
    tw_gr_ult = float(np.interp(ult, tw["TVT"], tw["GR"])) if len(tw) else np.nan
    tw_min, tw_max = (tw["TVT"].min(), tw["TVT"].max()) if len(tw) else (np.nan, np.nan)

    d = pd.DataFrame({
        "id": [f"{pozo}_{i}" for i in idx],
        "pozo": pozo,
        "i": idx,
        "n": n,
        "i0": i0,
        "frac_pos": idx / n,
        "i_rel": idx - i0,
        "d_md": md[idx] - md[i0 - 1],
        "dz": z[idx] - z[i0 - 1],
        "dx": x[idx] - x[i0 - 1],
        "dy": y[idx] - y[i0 - 1],
        "inc_loc": inc_loc[idx],
        "inc_conocida": inc_k,
        "pend_tvt_conocida": pend_tvt_k,
        "ult_tvt": ult,
        "z_ult": z[i0 - 1],
        "off_ult": ult - z[i0 - 1],
        "gr_s51": gr_s51[idx],
        "gr_s301": gr_s301[idx],
        "gr_nan_ventana": gr_nan_v[idx],
        "gr_med_conocida": gr_med_k,
        "gr_std_conocida": gr_std_k,
        "tw_gr_ult": tw_gr_ult,
        "tw_arriba": tw_max - ult,
        "tw_abajo": ult - tw_min,
    })
    if params_alin is not None:
        al = alinea_gr(h, t, **params_alin)
        d["tvt_alin"] = al["tvt"][idx - i0]
        d["delta_alin"] = d["tvt_alin"] - ult
        d["res_alin"] = al["res"][idx - i0]
        d["corr_cal"], d["b_cal"], d["sigma_cal"] = al["corr"], al["b"], al["sigma"]
    d["dxy"] = np.hypot(d["dx"], d["dy"])
    d["gr_dif"] = d["gr_s51"] - gr_med_k
    if "TVT" in h and h["TVT"].iloc[idx].notna().all():
        d["tvt"] = h["TVT"].to_numpy(float)[idx]
        d["delta"] = d["tvt"] - ult
    return d


COLUMNAS_ALIN = ["delta_alin", "res_alin", "corr_cal", "b_cal", "sigma_cal"]

COLUMNAS_BASE = [
    "i_rel", "frac_pos", "n", "i0", "d_md", "dz", "dx", "dy", "dxy", "inc_loc",
    "inc_conocida", "pend_tvt_conocida", "z_ult", "off_ult", "ult_tvt",
    "gr_s51", "gr_s301", "gr_nan_ventana", "gr_med_conocida", "gr_std_conocida",
    "gr_dif", "tw_gr_ult", "tw_arriba", "tw_abajo",
]


def tabla_atributos(split="train", paso=10, raiz=RAIZ, cache=None, params_alin=None, max_pozos=None):
    """Atributos de todos los pozos. Si `cache` existe, se lee de ahi."""
    if cache is not None and Path(cache).exists():
        return pd.read_parquet(cache)
    partes = []
    pozos = lista_pozos(split, raiz)
    if max_pozos:
        pozos = pozos[:max_pozos]
    for k, p in enumerate(pozos):
        h, t = carga_pozo(p, split, raiz)
        partes.append(atributos_pozo(h, t, p, paso, params_alin))
        if (k + 1) % 100 == 0:
            print(k + 1, "pozos")
    tabla = pd.concat(partes, ignore_index=True)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        tabla.to_parquet(cache)
    return tabla
