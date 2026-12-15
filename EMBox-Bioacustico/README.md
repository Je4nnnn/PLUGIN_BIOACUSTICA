# EMBox-Bioacústico (v2.0.0) — Prototipo Standalone

Prototipo local en **Python 3.12** (PySide6 + Matplotlib + Parselmouth/Praat + SciPy) alineado con el **Informe 2** y la **Presentación**, diseñado para operar de forma autónoma hoy y con contrato JSON explícito para su **futura integración en EMBox**.

> **Principio rector:** herramienta de apoyo bioacústico explicable y trazable para especialistas humanos. **No** incluye estimador de emociones ni detector automático de mentiras.

## Qué implementa
1. **5 familias bioacústicas reproducibles:** Prosodia (`F0`), Energía digital (`rms_dbfs`), Calidad vocal (`HNR`, `CPPS`, `jitter`/`shimmer` condicionados a `voiced_ratio >= 0.80`), Espectro/tracto vocal (`centroide`, `pendiente`, `balance` y formantes `F1–F3` condicionados a `voiced_ratio >= 0.65`) y Temporalidad/interacción (pausas intra-habla, latencia, velocidad del habla y tasa de articulación).
2. **3 indicadores compuestos explicables (sin estimador emocional):**
   - *Índice de Convergencia Multivariada.*
   - *Índices Exploratorios por Dimensión Vocal* + tendencia sostenida por bloques.
   - *Índice de Confiabilidad y Calidad del Segmento* (`ALTA` / `MEDIA` / `INSUFICIENTE`, origen `original` vs `eq_derived`, `null` con motivo).
3. **Calibración en estado calmado (`>= 4000 ms`):** asistente sugeridor + confirmación manual (`Mediana` y `1,4826 × MAD`), sin asumir neutralidad al inicio.
4. **Foco exclusivo en el sujeto de interés + pregunta previa:** excluye entrevistador/solapamientos y muestra el turno precedente.
5. **Trazabilidad versionada inmutable (`5–10 s → 5–11 s`):** conserva todas las versiones anteriores con `delta_from_prev`, autor y motivo.
6. **Entorno acústico exterior (Maher, 2018):** mantiene el audio original intacto (`SHA-256`) y permite anotar sonidos externos (ej. canto de ave).
7. **Guía Humana SCAnS + CBCA (Anexo A):** checklist exclusivamente manual dentro del inspector (nunca automático).
8. **Meta futura EMBox:** exporta `embox_future_contract.json` (`onPlay`, `onStop`, `onSeek`, `onResize`, `onAnalyze`, `onPromotePIN`), `reporte_bioacustico.json`, `mediciones_ventanas.csv` y proyecto `EMBOX_LOCAL` (`project.json` en ms + WAV `SHA-256`).

## Ejecución rápida
- **Abrir interfaz standalone:** ejecutar `Iniciar_EMBox_Bioacustico.cmd` (o `.\.venv\Scripts\python.exe -m embox_bioacustico gui`)
- **Ejecutar demo por CLI:** `.\.venv\Scripts\python.exe -m embox_bioacustico demo`
- **Correr pruebas automatizadas:** `.\.venv\Scripts\pytest.exe -v`
