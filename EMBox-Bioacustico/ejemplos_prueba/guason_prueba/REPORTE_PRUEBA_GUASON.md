# Reporte de Prueba Exploratoria — Audio de Ejemplo (`El Interrogatorio del Guason Español Latino [MPdQ49bfXMk].wav`)

> **Naturaleza de la prueba:** Audio cinematográfico doblado al español latino utilizado exclusivamente como prueba técnica de estrés acústico del prototipo `EMBox-Bioacústico` (`v2.0.0`). No corresponde a una entrevista pericial real ni contiene archivo de diarización `turns_verbal.json`. El `.wav` original (~58,7 MB) **no** se incluye en el repositorio Git (excluido por `.gitignore`).

---

## 1. Ficha técnica del audio y cadena de custodia

- **Archivo analizado (local):** `El Interrogatorio del Guason Español Latino [MPdQ49bfXMk].wav`
- **SHA-256:** `c4f4e9c092931ba74b5e8e0ed3f19d949a0f20dd6b0b9b44b03d54172141c50f`
- **Origen declarado (`audio_origin`):** `original` (`normalization: "ninguna"`, canal `0`)
- **Duración total:** `306027 ms` (`~5 min 06 s`)
- **Frecuencia de muestreo:** `48000 Hz`
- **Canales:** `2` (estéreo; análisis realizado sobre canal `0`)
- **Sensibilidad aplicada:** `media`
- **Evento ambiental registrado:** `0–306027 ms` — `"Banda sonora / efectos cinematográficos y dos voces sin diarización (audio ejemplo de película)"`

---

## 2. Calibración de línea base en tramo calmado

Se ejecutó `suggest_calm_windows` (ventanas de `4000 ms`) para identificar los segmentos con menor dispersión tonal y energía moderada, seleccionando los dos principales tramos sugeridos:

| Rango (ms) | Tiempo aprox. | Observación de entrada (`suggest_calm_windows`) |
|---|---|---|
| `182000–186000` | `03:02 – 03:06` | `f0_median_hz: 127.668 Hz`, `f0_range_st: 8.5868 st`, `rms_dbfs: -33.1275 dBFS`, `voiced_ratio: 0.5`, `hnr_db: 8.0581 dB` |
| `189000–193000` | `03:09 – 03:13` | `f0_median_hz: 131.949 Hz`, `f0_range_st: 5.3697 st`, `rms_dbfs: -32.4276 dBFS`, `voiced_ratio: 0.5126`, `hnr_db: 8.8972 dB` |

*(Otros candidatos sugeridos por el motor fueron `250000–254000 ms`, `100000–104000 ms` y `60000–64000 ms`.)*

### Estadísticos robustos resultantes de la línea base (`Mediana` / `MAD` / `escala`)

| Parámetro | Mediana | MAD | Escala aplicada | Unidad | Familia |
|---|---:|---:|---:|---|---|
| `f0_median_hz` | `130.438` | `4.592` | `8.0` | `Hz` | `prosodia` |
| `f0_range_st` | `7.7655` | `1.6097` | — | `semitonos` | `prosodia` |
| `rms_dbfs` | `-32.7683` | `2.0367` | `3.0195` | `dBFS` | `energia` |
| `rms_variability_db` | `9.7836` | `1.1803` | — | `dB` | `energia` |
| `hnr_db` | `8.1976` | `0.6448` | — | `dB` | `calidad_voz` |
| `cpp_db` | `5.1374` | `0.2617` | — | `dB` | `calidad_voz` |
| `centroid_hz` | `1861.145` | `130.04` | — | `Hz` | `espectral` |
| `spectral_tilt_db_oct` | `-3.9994` | `1.081` | — | `dB/octava` | `espectral` |
| `low_high_db` | `7.3079` | `3.3715` | — | `dB` | `espectral` |
| `low_energy_ratio` | `0.2248` | `0.0555` | — | `proporcion` | `espectral` |
| `pause_ratio` | `0.0` | `0.0` | — | `proporcion` | `temporal` |

---

## 3. Resultados cuantitativos del análisis completo (`612` ventanas)

- **Ventanas deslizantes totales (`2000 ms`, paso `500 ms`):** `612`
- **Distribución de calidad de señal:**
  - `ALTA`: `37` ventanas (coinciden exactamente con las `37` ventanas donde `f1_median_hz` fue calculado, ya que `voiced_ratio >= 0.65`)
  - `MEDIA`: `294` ventanas
  - `INSUFICIENTE`: `281` ventanas (todas con `f0_median_hz = null` en silencios, música o golpes sin fonación medible; **cero** valores inventados con `0.0`)
- **Ventanas con recorte (`clipping_ratio >= 0.01`):** `0`
- **Rango observado de F0 válido:** mínimo `81.668 Hz` (`226500–228500 ms`, calidad `MEDIA`) hasta máximo `346.54 Hz` (`139000–141000 ms`, calidad `MEDIA`).
- **Pico máximo de RMS:** `-15.8547 dBFS` (`298000–300000 ms`, calidad `INSUFICIENTE` — efecto/ruido de escena sin fonación clara).
- **Candidatos de alerta bioacústica generados:** `193` total, de los cuales `45` alcanzan convergencia de `>= 3` familias (`convergence_families >= 3`).

### Top 5 candidatos ordenados por `convergence_score`

| ID | Tramo (ms) | Tiempo aprox. | Calidad | Familias | Score | F0 (Hz) | RMS (dBFS) | CPP (dB) | Resumen automático |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `C0126` | `241000–243000` | `04:01 – 04:03` | `MEDIA` | `1` | `20.265` | `292.558` | `-26.5686` | `6.9396` | `F0 +162 Hz sobre línea base` |
| `C0064` | `141000–143500` | `02:21 – 02:23.5` | `ALTA` | `1` | `17.956` | `274.083` | `-26.4427` | `7.7651` | `F0 +144 Hz sobre línea base` |
| `C0178` | `281000–283500` | `04:41 – 04:43.5` | `MEDIA` | `2` | `17.192` | `322.025` | `-26.2748` | `7.3247` | `F0 +192 Hz sobre línea base` |
| `C0127` | `241500–243500` | `04:01.5 – 04:03.5` | `MEDIA` | `2` | `16.907` | `312.234` | `-19.6991` | `6.5231` | `F0 +182 Hz sobre línea base · Nivel +13.1 dBFS` |
| `C0062` | `139000–141000` | `02:19 – 02:21` | `MEDIA` | `2` | `16.579` | `346.540` | `-27.5928` | `5.1151` | `F0 +216 Hz sobre línea base · Tensión vocal alta` |

Ejemplos adicionales con `convergence_families >= 3`:
- `C0001` (`2500–4500 ms`): score `12.859`, `f0_median_hz = 321.49 Hz`, resumen `"F0 +191 Hz sobre línea base · Tensión vocal alta"`.
- `C0005` (`15000–17000 ms`): score `12.242`, `f0_median_hz = 284.458 Hz`, resumen `"F0 +154 Hz sobre línea base · Tensión vocal alta"`.

---

## 4. Hallazgos metodológicos confirmados con esta prueba

1. **Comportamiento seguro frente a tramos sin voz:** En las `281` ventanas clasificadas como `INSUFICIENTE`, el motor devolvió `f0_median_hz = null` y no extrapoló formantes (`f1_median_hz` solo se habilitó en las `37` ventanas donde `voiced_ratio >= 0.65`).
2. **Necesidad empírica de diarización (`turns_verbal.json`):** Al no existir separación previa de hablantes en el clip de película, coexisten dos voces (interrogador y sujeto interrogado) bajo una misma línea base global (`130.438 Hz`). Esto demuestra en la práctica por qué en entrevistas periciales reales el análisis bioacústico debe restringirse al sujeto de interés (`subject_id`) usando los turnos verbales.
3. **Separación de entorno sonoro exterior:** La música incidental y los golpes de escena producen energía alta (`-15.8547 dBFS` en `298000–300000 ms`) con calidad `INSUFICIENTE`, reforzando la necesidad de anotar `ambient_events` antes de interpretar cualquier variación vocal.

---

## 5. Artefactos generados en esta carpeta

- `resumen_prueba_guason.json`: resumen compacto de la ejecución y top 5 de candidatos.
- `reporte_bioacustico.json`: salida estructurada completa del análisis (`embox-bioacustico/2.0`, 612 ventanas y 193 candidatos).
- `mediciones_ventanas.csv`: tabla de las 612 ventanas lista para inspección en planilla o Python.
- `embox_future_contract.json`: paquete conforme al contrato futuro `embox-future-plugin-contract/1.0`.
