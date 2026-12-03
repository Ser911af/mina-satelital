# Monitoreo satelital de una mina a cielo abierto con una U-Net

> **EN · Satellite mine monitoring.** A U-Net trained on free Sentinel-2 imagery maps the disturbed area (pits, dumps, roads, facilities) of an open-pit mine on every clear image, beyond the yearly land-cover maps that stop in 2023. On an area and a year it never saw, it reaches an IoU of **0.61 vs 0.34** for a vegetation-index threshold. Between March 2018 and March 2025 it finds **13 km² of new mining front** and **6.5 km² that stopped looking disturbed** (possible rehabilitation).

**Decisión que apoya:** ¿cuánto y dónde avanza el frente minero, y qué áreas se están rehabilitando, sin esperar al levantamiento topográfico ni al informe anual? Sirve para seguimiento de operación, para reportes ambientales y para auditar a contratistas.

**Zona:** Cerrejón (La Guajira, Colombia), mina de carbón a cielo abierto, legal y pública. Unos 15 × 13 km.

![Cambio 2018-2025](reports/cambio.png)

## Datos (todos gratuitos)
- **Sentinel-2 L2A** (Copernicus, ESA), 10 m: una imagen limpia por año, 2018–2026, casi todas de la temporada seca. Acceso por Microsoft Planetary Computer.
- **Etiquetas:** mapa anual de cobertura de Impact Observatory (2017–2023), clases "construido" + "suelo desnudo" = **área intervenida**.

## Lo que hubo que resolver
1. **Las etiquetas no eran consistentes.** El mapa anual marca el mismo tajo unos años como "suelo desnudo", otros como "construido" y otros como "pastizal". La clase "desnudo" sola bajaba de 4,8 % a 1,1 % mientras los tajos crecían. Se usó la unión construido + desnudo, más estable.
2. **Cambio de formato de Sentinel-2.** Desde enero de 2022 los valores traen un desplazamiento de +1.000. Sin corregirlo, el modelo confunde el cambio de formato con un cambio en el terreno.
3. **Prueba sin trampa.** El modelo se entrena con 2018–2021 y solo con el 75 % oeste de la zona; se prueba con 2023 en la franja este, que nunca vio en ningún año. Así no puede aprenderse de memoria dónde están los tajos.

## Resultado

| Método | IoU en 2023, franja este (no vista) |
|---|---|
| Umbral de vegetación (NDVI < 0,10), elegido con los datos de entrenamiento | 0,34 |
| **U-Net** (8 canales: 6 bandas + NDVI + índice de suelo desnudo) | **0,61** |

IoU: intersección sobre unión entre lo que marca el modelo y la etiqueta (1 = perfecto). La etiqueta misma tiene ruido, así que 0,61 frente a 0,34 es la comparación que importa.

![Área por año](reports/linea_tiempo.png)

- El área intervenida pasa de unos **34 km² (2018) a 40 km² (2025)**.
- **Ojo con el zigzag:** las imágenes de enero y febrero, con más vegetación verde, marcan menos área que las de marzo. Para un seguimiento serio hay que comparar siempre la misma época del año o combinar varias imágenes por periodo. La de 2026 es de agosto (lluvias) y no es comparable con las demás.
- "Dejó de verse intervenido" no prueba rehabilitación: puede ser revegetación, agua o un cambio de material. Es una alerta para revisar en campo, no un certificado.

## Cómo correrlo
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt        # en Mac: .venv/bin/python
.venv/Scripts/python src/descargar.py      # ~170 MB, sin cuenta
.venv/Scripts/python src/entrenar_unet.py  # ~40 min en CPU; en Mac con chip Apple se puede usar device="mps"
.venv/Scripts/python src/aplicar.py
```

## Siguientes pasos para un uso real
- Un mapa por mes combinando las imágenes sin nubes de cada mes, con alerta automática cuando aparece un frente nuevo fuera del polígono autorizado.
- Etiquetas propias dibujadas sobre unas pocas imágenes para quitar el ruido del mapa global.

---
Contiene datos modificados de Copernicus Sentinel (2018–2026). Etiquetas: Impact Observatory, Microsoft y Esri (CC BY 4.0).
Autor: Sergio Andrés López · [sergioandreslopez.com](https://sergioandreslopez.com) · Licencia MIT (el código).
