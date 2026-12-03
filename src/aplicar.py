"""Aplica la U-Net a todas las imágenes: área intervenida por año y mapa de cambio 2018 -> último año seco.

Salidas en reports/: linea_tiempo.png, cambio.png, area_por_anio.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).parent))
from comun import fechas, reflectancia, rgb  # noqa: E402
from entrenar_unet import UNet, entrada, predecir  # noqa: E402

R = Path("reports")
KM2_POR_PIXEL = 100 / 1e6


def main():
    ck = torch.load("modelos/unet_intervenido.pt", weights_only=False)
    modelo = UNet(); modelo.load_state_dict(ck["estado"])
    mascaras, filas = {}, []
    for f in fechas():
        m = predecir(modelo, entrada(f), ck["mu"], ck["sd"]) > 0.5
        mascaras[f] = m
        filas.append({"fecha": f, "km2_intervenidos": round(m.sum() * KM2_POR_PIXEL, 2),
                      "temporada": "seca" if int(f[5:7]) <= 4 or int(f[5:7]) == 12 else "lluvias"})
        print(filas[-1])
    df = pd.DataFrame(filas); df.to_csv(R / "area_por_anio.csv", index=False)

    # Línea de tiempo
    fig, ax = plt.subplots(figsize=(8, 3.4))
    seca = df[df.temporada == "seca"]
    ax.plot(pd.to_datetime(seca.fecha), seca.km2_intervenidos, "o-", color="#c0392b", lw=2)
    meses = ["", "ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
    for _, r in seca.iterrows():
        ax.annotate(meses[int(r.fecha[5:7])], (pd.to_datetime(r.fecha), r.km2_intervenidos), fontsize=8,
                    color="#4f5d70", textcoords="offset points", xytext=(0, -14), ha="center")
    for _, r in df[df.temporada != "seca"].iterrows():
        ax.plot(pd.to_datetime(r.fecha), r.km2_intervenidos, "o", mfc="white", color="#c0392b")
        ax.annotate("temporada de lluvias", (pd.to_datetime(r.fecha), r.km2_intervenidos), fontsize=8,
                    textcoords="offset points", xytext=(-40, 10))
    ax.set_ylabel("km² intervenidos"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Área intervenida por año (las imágenes de ene-feb, con más vegetación, marcan menos)", fontsize=10)
    fig.tight_layout(); fig.savefig(R / "linea_tiempo.png", dpi=140); plt.close(fig)

    # Mapa de cambio entre la primera y la última imagen de temporada seca
    f0, f1 = seca.fecha.iloc[0], seca.fecha.iloc[-1]
    a, b = mascaras[f0], mascaras[f1]
    cambio = np.zeros(a.shape, np.uint8)
    cambio[a & b] = 1; cambio[~a & b] = 2; cambio[a & ~b] = 3
    km = {k: round((cambio == v).sum() * KM2_POR_PIXEL, 1) for k, v in [("sigue", 1), ("nuevo", 2), ("recuperado", 3)]}
    cmap = ListedColormap([(0, 0, 0, 0), (0.45, 0.45, 0.45, 0.55), (0.85, 0.15, 0.15, 0.85), (0.1, 0.65, 0.3, 0.85)])
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
    ax[0].imshow(rgb(reflectancia(f0))); ax[0].set_title(f"Sentinel-2 · {f0}")
    ax[1].imshow(rgb(reflectancia(f1))); ax[1].set_title(f"Sentinel-2 · {f1}")
    ax[2].imshow(rgb(reflectancia(f1)) * 0.6 + 0.4); ax[2].imshow(cambio, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax[2].set_title("Cambio detectado por la U-Net")
    from matplotlib.patches import Patch
    ax[2].legend(handles=[Patch(color=(0.85, 0.15, 0.15), label=f"Nuevo frente: {km['nuevo']} km²"),
                          Patch(color=(0.1, 0.65, 0.3), label=f"Dejó de verse intervenido (posible rehabilitación): {km['recuperado']} km²"),
                          Patch(color=(0.45, 0.45, 0.45), label=f"Sigue intervenido: {km['sigue']} km²")],
                 loc="lower center", bbox_to_anchor=(0.5, -0.17), fontsize=9, frameon=False)
    for x in ax: x.axis("off")
    fig.tight_layout(); fig.savefig(R / "cambio.png", dpi=110); plt.close(fig)
    print("cambio", f0, "->", f1, km)


if __name__ == "__main__":
    main()
