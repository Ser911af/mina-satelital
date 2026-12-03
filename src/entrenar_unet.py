"""U-Net que segmenta el área intervenida (tajos, botaderos, vías, instalaciones) en Sentinel-2.

Etiquetas: mapa anual de cobertura de Impact Observatory, clases "construido" + "suelo desnudo".
Separación honesta, en tiempo Y en espacio:
  - entrenamiento: 2018-2021, solo el 75 % oeste de la zona
  - validación (parada temprana): 2022, 75 % oeste
  - prueba: 2023 en la franja ESTE (25 %), que el modelo nunca vio en ningún año
Línea base: umbral sobre el índice de suelo desnudo (BSI) o el NDVI, elegido con los datos de entrenamiento.

Uso: .venv/Scripts/python src/entrenar_unet.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from comun import DATA, fechas, indices, reflectancia  # noqa: E402

import rasterio  # noqa: E402

REPORTS = Path("reports"); MODELOS = Path("modelos")
INTERVENIDO = [7, 8]
TRAIN_ANIOS, VAL_ANIO, TEST_ANIO = ["2018", "2019", "2020", "2021"], "2022", "2023"
PARCHE, LOTE, PASOS = 128, 16, 1500
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)


def etiqueta(anio):
    with rasterio.open(DATA / f"lulc_{anio}.tif") as s:
        return np.isin(s.read(1), INTERVENIDO).astype(np.float32)


def entrada(fecha):
    r = reflectancia(fecha)
    ndvi, bsi = indices(r)
    return np.concatenate([r, ndvi[None], bsi[None]]).astype(np.float32)


def bloque(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, c_in=8, b=16):
        super().__init__()
        self.e1, self.e2, self.e3 = bloque(c_in, b), bloque(b, 2 * b), bloque(2 * b, 4 * b)
        self.centro = bloque(4 * b, 8 * b)
        self.u3, self.d3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), bloque(8 * b, 4 * b)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), bloque(4 * b, 2 * b)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * b, b, 2, 2), bloque(2 * b, b)
        self.salida = nn.Conv2d(b, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        c = self.centro(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(c), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.salida(d1)


def predecir(modelo, x, mu, sd, tam=256, borde=32):
    """Predice una imagen completa por ventanas con solape, para evitar bordes."""
    modelo.eval()
    _, H, W = x.shape
    xn = (x - mu[:, None, None]) / sd[:, None, None]
    pad = np.pad(xn, ((0, 0), (borde, borde + tam), (borde, borde + tam)), mode="reflect")
    out = np.zeros((H + tam, W + tam), np.float32)
    with torch.no_grad():
        for i in range(0, H, tam):
            for j in range(0, W, tam):
                v = torch.from_numpy(pad[None, :, i:i + tam + 2 * borde, j:j + tam + 2 * borde].copy())
                p = torch.sigmoid(modelo(v))[0, 0, borde:-borde, borde:-borde].numpy()
                out[i:i + tam, j:j + tam] = p
    return out[:H, :W]


def iou(pred, y, m):
    p, t = pred[m].astype(bool), y[m].astype(bool)
    return float((p & t).sum() / max((p | t).sum(), 1))


def main():
    REPORTS.mkdir(exist_ok=True); MODELOS.mkdir(exist_ok=True)
    por_anio = {f[:4]: f for f in fechas()}
    X = {a: entrada(por_anio[a]) for a in TRAIN_ANIOS + [VAL_ANIO, TEST_ANIO]}
    Y = {a: etiqueta(a) for a in X}
    _, H, W = X[TEST_ANIO].shape
    corte = int(W * 0.75)
    oeste = np.zeros((H, W), bool); oeste[:, :corte] = True
    este = ~oeste

    pila = np.stack([X[a][:, :, :corte] for a in TRAIN_ANIOS])
    mu, sd = pila.mean(axis=(0, 2, 3)), pila.std(axis=(0, 2, 3)) + 1e-6

    # --- Línea base: mejor umbral único sobre BSI o NDVI, elegido en entrenamiento ---
    mejor = (0, None, None)
    for canal, nombre, signo in [(7, "BSI", 1), (6, "NDVI", -1)]:
        for u in np.linspace(-0.4, 0.6, 101):
            s = np.mean([iou(signo * X[a][canal] > signo * u, Y[a], oeste) for a in TRAIN_ANIOS])
            if s > mejor[0]:
                mejor = (s, nombre, (canal, signo, float(u)))
    _, nombre_b, (canal_b, signo_b, u_b) = mejor
    base_test = signo_b * X[TEST_ANIO][canal_b] > signo_b * u_b

    # --- U-Net ---
    modelo = UNet()
    opt = torch.optim.AdamW(modelo.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=PASOS)
    perdida_bce = nn.BCEWithLogitsLoss()

    def dice(logits, y):
        p = torch.sigmoid(logits)
        return 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)

    Xn = {a: (X[a] - mu[:, None, None]) / sd[:, None, None] for a in X}
    mejor_val, estado = -1, None
    for paso in range(1, PASOS + 1):
        modelo.train()
        xs, ys = [], []
        for _ in range(LOTE):
            a = np.random.choice(TRAIN_ANIOS)
            i = np.random.randint(0, H - PARCHE); j = np.random.randint(0, corte - PARCHE)
            x = Xn[a][:, i:i + PARCHE, j:j + PARCHE]; y = Y[a][i:i + PARCHE, j:j + PARCHE]
            k = np.random.randint(4)  # aumentos: rotaciones y espejos
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
            xs.append(x.copy()); ys.append(y.copy())
        xb, yb = torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))[:, None]
        opt.zero_grad()
        logits = modelo(xb)
        l = perdida_bce(logits, yb) + dice(logits, yb)
        l.backward(); opt.step(); sched.step()
        if paso % 150 == 0:
            pv = predecir(modelo, X[VAL_ANIO], mu, sd) > 0.5
            v = iou(pv, Y[VAL_ANIO], oeste)
            print(f"paso {paso}: pérdida {l.item():.3f} · IoU validación 2022 {v:.3f}", flush=True)
            if v > mejor_val:
                mejor_val, estado = v, {k: t.clone() for k, t in modelo.state_dict().items()}
    modelo.load_state_dict(estado)
    torch.save({"estado": estado, "mu": mu, "sd": sd}, MODELOS / "unet_intervenido.pt")

    prob = predecir(modelo, X[TEST_ANIO], mu, sd)
    res = {
        "objetivo": "área intervenida (construido + suelo desnudo, Impact Observatory)",
        "prueba": f"{TEST_ANIO}, franja este (25 %) nunca vista",
        "linea_base": {"metodo": f"umbral {nombre_b} {'>' if signo_b > 0 else '<'} {u_b:.2f}",
                       "IoU": round(iou(base_test, Y[TEST_ANIO], este), 3)},
        "unet": {"IoU": round(iou(prob > 0.5, Y[TEST_ANIO], este), 3), "IoU_validacion_2022": round(mejor_val, 3)},
        "unet_mismo_anio_zona_oeste": round(iou(prob > 0.5, Y[TEST_ANIO], oeste), 3),
    }
    (REPORTS / "metricas_unet.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
