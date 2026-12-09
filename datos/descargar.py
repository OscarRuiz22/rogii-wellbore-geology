"""Descarga los datos de la competencia con la API de Kaggle.

Uso (desde la raiz del repo):
    uv run python datos/descargar.py

Requiere haber aceptado las reglas de la competencia en kaggle.com y estar
autenticado (kaggle auth login). Los datos no se suben al repositorio.
"""
import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

SLUG = "rogii-wellbore-geology-prediction"
DESTINO = Path(__file__).parent / "crudos"


def main():
    DESTINO.mkdir(exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    api.competition_download_files(SLUG, path=str(DESTINO), quiet=False)

    for z in DESTINO.glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            f.extractall(DESTINO)
        z.unlink()

    print("\nArchivos descargados:")
    for p in sorted(DESTINO.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(DESTINO)}  ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()