"""Descarga la zona de la mina: una imagen Sentinel-2 limpia por año y el mapa anual de cobertura.

Todo queda en la misma grilla (UTM 18N, 10 m) para que píxel a píxel coincidan.
Fuente: Microsoft Planetary Computer (acceso anónimo).

Uso: .venv/Scripts/python src/descargar.py
"""
from pathlib import Path

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

ZONA = "cerrejon"
BBOX = [-72.72, 11.02, -72.58, 11.14]        # lon/lat: tajos de Cerrejón, La Guajira
CRS = "EPSG:32618"
RES = 10
BANDAS = ["B02", "B03", "B04", "B08", "B11", "B12"]   # azul, verde, rojo, NIR, SWIR1, SWIR2
SCL_MALOS = [0, 1, 3, 8, 9, 10]   # sin dato, saturado, sombra de nube, nubes, cirros
OUT = Path("data") / ZONA

xmin, ymin, xmax, ymax = transform_bounds("EPSG:4326", CRS, *BBOX)
xmin, ymax = np.floor(xmin / RES) * RES, np.ceil(ymax / RES) * RES
ANCHO, ALTO = int((xmax - xmin) // RES), int((ymax - ymin) // RES)
TRANSFORM = from_origin(xmin, ymax, RES, RES)


def leer(href, remuestreo=Resampling.bilinear):
    with rasterio.open(href) as src, WarpedVRT(src, crs=CRS, transform=TRANSFORM, width=ANCHO,
                                               height=ALTO, resampling=remuestreo) as vrt:
        return vrt.read(1)


def guardar(nombre, arr):
    perfil = dict(driver="GTiff", width=ANCHO, height=ALTO, count=arr.shape[0], dtype=arr.dtype,
                  crs=CRS, transform=TRANSFORM, compress="deflate")
    with rasterio.open(OUT / nombre, "w", **perfil) as dst:
        dst.write(arr)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=pc.sign_inplace)
    items = list(cat.search(collections=["sentinel-2-l2a"], bbox=BBOX, datetime="2018-01-01/2026-12-01",
                            query={"eo:cloud_cover": {"lt": 20}}).items())
    print(f"Grilla {ANCHO}x{ALTO} px · {len(items)} escenas candidatas")

    por_anio = {}
    for it in sorted(items, key=lambda i: i.properties["eo:cloud_cover"]):
        a = it.datetime.year
        if a in por_anio and por_anio[a][1] >= 0.995:
            continue
        scl = leer(it.assets["SCL"].href, Resampling.nearest)
        limpio = float((~np.isin(scl, SCL_MALOS)).mean())
        if a not in por_anio or limpio > por_anio[a][1]:
            por_anio[a] = (it, limpio, scl)
    for a, (it, limpio, scl) in sorted(por_anio.items()):
        fecha = it.datetime.strftime("%Y-%m-%d")
        if limpio < 0.95:
            print(f"{a}: la mejor ({fecha}) solo tiene {limpio:.0%} limpio, se omite")
            continue
        bandas = np.stack([leer(it.assets[b].href) for b in BANDAS]).astype(np.uint16)
        guardar(f"s2_{fecha}.tif", bandas)
        guardar(f"scl_{fecha}.tif", scl[None].astype(np.uint8))
        print(f"{a}: {fecha} · {limpio:.1%} limpio")

    for it in cat.search(collections=["io-lulc-annual-v02"], bbox=BBOX).items():
        anio = it.properties["start_datetime"][:4]
        guardar(f"lulc_{anio}.tif", leer(it.assets["data"].href, Resampling.nearest)[None].astype(np.uint8))
        print(f"cobertura {anio} lista")


if __name__ == "__main__":
    main()
