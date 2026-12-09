"""Bitacora: un renglon por experimento en experimentos.csv."""
import csv
from datetime import date
from pathlib import Path

RUTA = Path(__file__).resolve().parent.parent / "experimentos.csv"
CAMPOS = ["id", "fecha", "descripcion", "atributos", "modelo", "hiperparametros",
          "rmse_validacion", "rmse_lb_publico", "notas"]


def registrar(descripcion, atributos, modelo, hiperparametros, rmse_validacion,
              rmse_lb_publico="", notas=""):
    if not RUTA.exists() or RUTA.stat().st_size == 0:
        with open(RUTA, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CAMPOS)
    with open(RUTA, newline="", encoding="utf-8") as f:
        n = max(sum(1 for _ in csv.reader(f)) - 1, 0)
    fila = [n + 1, date.today().isoformat(), descripcion, atributos, modelo,
            hiperparametros, round(float(rmse_validacion), 4), rmse_lb_publico, notas]
    with open(RUTA, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(fila)
    print("registrado experimento", n + 1)
