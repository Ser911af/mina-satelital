"""Lectura común: reflectancia corregida, índices y etiquetas."""
from pathlib import Path
import numpy as np
import rasterio

DATA = Path("data/cerrejon")
DESNUDO = 8   # clase "Bare ground" del mapa anual de cobertura (Impact Observatory)


def fechas():
    return sorted(p.stem[3:] for p in DATA.glob("s2_*.tif"))


def reflectancia(fecha):
    """6 bandas en reflectancia 0-1. Desde 2022-01-25 Sentinel-2 L2A trae un offset de +1000."""
    with rasterio.open(DATA / f"s2_{fecha}.tif") as src:
        dn = src.read().astype(np.float32)
    offset = 1000 if fecha >= "2022-01-25" else 0
    return np.clip((dn - offset) / 10000, 0, 1)


def indices(r):
    azul, verde, rojo, nir, swir1, swir2 = r
    ndvi = (nir - rojo) / (nir + rojo + 1e-6)
    bsi = ((swir1 + rojo) - (nir + azul)) / ((swir1 + rojo) + (nir + azul) + 1e-6)   # índice de suelo desnudo
    return ndvi, bsi


def etiqueta(anio):
    with rasterio.open(DATA / f"lulc_{anio}.tif") as src:
        c = src.read(1)
    return (c == DESNUDO).astype(np.uint8), c == 0


def rgb(r, brillo=3.0):
    return np.clip(np.transpose(r[[2, 1, 0]], (1, 2, 0)) * brillo, 0, 1)
