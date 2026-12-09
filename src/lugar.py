"""Lugar equivalente de un puntaje en la tabla privada final de Kaggle.

Uso (desde la raiz del repo):
    uv run python src/lugar.py leaderboard/tabla_privada.csv 14.488

La tabla se descarga desde la pestana Leaderboard de la competencia.
Como la metrica es RMSE, menor es mejor.
"""
import sys

import pandas as pd


def main(ruta, puntaje):
    t = pd.read_csv(ruta)
    col = next((c for c in t.columns if c.lower() == "score"), None)
    if col is None:
        raise SystemExit(f"No encuentro la columna Score. Columnas: {list(t.columns)}")
    s = t[col].dropna().astype(float).sort_values().reset_index(drop=True)
    n = len(s)
    lugar = int((s < puntaje).sum()) + 1
    print(f"equipos en la tabla: {n}")
    print(f"puntaje {puntaje}: lugar equivalente {lugar} ({100 * lugar / n:.1f}% superior)")
    for p in (0.10, 0.25, 0.50):
        k = int(p * n)
        print(f"  para entrar al {int(p * 100)}% superior hay que lograr RMSE <= {s.iloc[k - 1]:.3f} (lugar {k})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("uso: uv run python src/lugar.py tabla.csv puntaje")
    main(sys.argv[1], float(sys.argv[2]))
