# `bioacoustic-plugin` — Plugin de Análisis Bioacústico Especializado para EMBox

Módulo de escritorio en **Python 3.12** con **Viewer Especializado (PySide6 + Matplotlib)** y **servidor HTTP local (`127.0.0.1:8765`) con CORS**, desarrollado para integrarse con la Línea de Tiempo de **EMBox v3 (Joaquín)**, el canal acústico general y verbal (**Matías**) y exportar proyectos compatibles con **EMBOX_LOCAL v0.5**.

> **Principio rector:** herramienta de apoyo bioacústico cuantitativo y trazable para especialistas en acústica/fonética forense y analistas SCAnS. **No** es un detector automático de mentiras, engaño ni un clasificador diagnóstico de emociones humanas.

## Capacidades implementadas

1. **5 familias bioacústicas reproducibles (`Parselmouth/Praat` + `SciPy`):**
   - *Prosodia:* `f0_median_hz`, `f0_range_st` (`12·log2(p90/p10)`), `f0_slope_st_sec`, `f0_iqr_hz` + contorno F0 por cuadro.
   - *Energía digital:* `rms_dbfs` (nunca `dB SPL` sin calibración), `rms_variability_db`.
   - *Calidad vocal:* `hnr_db`, `cpp_db` (CPPS Praat), `jitter_local_pct` y `shimmer_local_pct` condicionados estrictamente a `voiced_ratio >= 0.80`.
   - *Espectro:* `centroid_hz`, `spectral_tilt_db_oct`, `low_high_db` + espectrograma sincronizado.
   - *Temporalidad:* `low_energy_ratio`, `voiced_ratio`, y detección de **pausas intra-habla** (`pause_count`, `pause_total_ms`, `pause_ratio`, `pause_intervals_ms`).
2. **4 indicadores compuestos explicables (desglosables, sin caja negra):**
   - *Convergencia Multivariada* (`convergence_families`, `triggered_families`, `convergence_score`).
   - *Índices Exploratorios por Dimensión Vocal* (`arousal_z`, `vocal_tension_z`, `interactional_fluency_z`) + tendencia sostenida de estado de ánimo (*mood trend*).
   - *Confiabilidad y Calidad del Segmento* (`ALTA` / `MEDIA` / `INSUFICIENTE`, origen `original` vs `eq_derived`, `null` con motivo explícito).
   - *Puerto Opcional Supervisado* (interfaz enchufable lista para corpus humano en español con evaluación *speaker-independent*; declarada inactiva sin pesos).
3. **Calibración de línea base en estado calmado (`≥ 4000 ms`):**
   - Nunca asume neutralidad inicial; incluye asistente para localizar tramos estables del sujeto de interés.
   - Soporta 1 o múltiples rangos (`ranges_ms`) y guarda versiones incrementales (`BL-0001`, `BL-0002`, ...) con `Mediana` y `1,4826 × MAD`.
4. **Foco exclusivo en el sujeto de interés + contexto previo (contrato Matías `turns_verbal.json`):**
   - Analiza solo turnos del `subject_of_interest`, mostrando siempre la pregunta/turno precedente (`previous_context`), latencia de respuesta, velocidad del habla y tasa de articulación.
5. **Trazabilidad versionada de ajustes (`5–10 s → 5–11 s`):**
   - Cada edición de bordes o transición `alerta (amarillo) → segmento (naranja) → pin (rojo) / descartado (gris)` crea una nueva versión en `revision_history` con `delta_from_prev` exacto.
6. **Perfilamiento del entorno acústico exterior (Maher, 2018):**
   - Preserva siempre el audio original intacto (`SHA-256`) y permite anotar sonidos de fondo externos relevantes (ej. canto de ave, sirena) separados del cálculo vocal.

## Inicio rápido

- **Preparar entorno:** ejecutar `Preparar_Entorno.cmd`
- **Abrir Viewer + Servidor HTTP (`127.0.0.1:8765`):** ejecutar `Iniciar_Plugin.cmd`
- **Ejecutar solo servidor HTTP para Joaquín:** ejecutar `Iniciar_Servidor_Solo_API.cmd`
- **Ver guía completa de endpoints GET/POST:** leer [GUIA_INTEGRACION_JOAQUIN.md](GUIA_INTEGRACION_JOAQUIN.md)
- **Ejecutar pruebas automatizadas:** `.\.venv\Scripts\pytest.exe -v`
