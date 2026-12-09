"""Carga de datos de ROGII y definicion de la zona de evaluacion.

En train, la columna TVT_input es una copia de TVT que viene vacia (NaN) desde
cierto renglon hasta el final del pozo. Esa zona vacia es la "zona de
evaluacion": igual que en la prueba, ahi hay que predecir TVT.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent / "datos" / "crudos"


def lista_pozos(split="train", raiz=RAIZ):
    """Ids (hash de 8 caracteres) de los pozos de un split."""
    archivos = (Path(raiz) / split).glob("*__horizontal_well.csv")
    return sorted(p.name.split("__")[0] for p in archivos)


def carga_pozo(pozo, split="train", raiz=RAIZ):
    """Devuelve (pozo_horizontal, typewell) como DataFrames."""
    base = Path(raiz) / split
    h = pd.read_csv(base / f"{pozo}__horizontal_well.csv")
    t = pd.read_csv(base / f"{pozo}__typewell.csv")
    return h, t


def zona_evaluacion(h):
    """Separa lo conocido de lo que hay que predecir.

    Devuelve (i0, ultimo_tvt): i0 es el primer renglon (posicional, empezando
    en 0, igual que el id del envio) donde TVT_input esta vacio, y ultimo_tvt es
    el ultimo valor conocido de TVT antes de esa zona.
    """
    vacio = h["TVT_input"].isna().to_numpy()
    if not vacio.any():
        raise ValueError("el pozo no tiene zona de evaluacion")
    i0 = int(vacio.argmax())
    ultimo_tvt = h["TVT_input"].iloc[:i0].dropna().iloc[-1]
    return i0, float(ultimo_tvt)


def rmse(error):
    """RMSE sobre todos los renglones juntos (asi lo calcula la competencia)."""
    error = np.asarray(error, dtype=float)
    return float(np.sqrt(np.mean(error ** 2)))
