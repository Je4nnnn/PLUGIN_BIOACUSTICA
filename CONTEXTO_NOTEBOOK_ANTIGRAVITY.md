# Contexto Completo del Proyecto y Guía de Entorno para Notebook (Antigravity)

Este documento reúne el contexto académico, las reglas de ingeniería, la arquitectura del código y los comandos exactos para continuar desarrollando y ejecutando **`EMBox-Bioacústico` (`v2.0.0`)** desde otro equipo (por ejemplo, tu notebook con Antigravity).

> **Instrucción rápida para Antigravity en el notebook:** cuando abras el proyecto en tu notebook, pídele a Antigravity:  
> *"Lee completo `CONTEXTO_NOTEBOOK_ANTIGRAVITY.md` y trabaja respetando todas sus reglas de diseño y alcance."*

---

## 1. Propósito Académico y Alcance Exacto

- **Contexto institucional:** Proyecto asociado al curso **Seminario de Informática** (Departamento de Ingeniería Informática — USACH, Chile), orientado a estudiar la factibilidad y construir el prototipo base de un futuro plugin especializado de análisis bioacústico de la voz para peritaje computacional y evaluación multimodal de entrevistas grabadas.
- **Línea de producto:** `EMBox-Bioacústico` v2.0.0 (`SCHEMA_VERSION = "embox-bioacustico/2.0"`), desarrollado como **aplicación standalone independiente** en Python + PySide6 con un **contrato de salida versionado** (`FUTURE_EMBOX_CONTRACT_VERSION = "embox-future-plugin-contract/1.0"`) preparado para integrarse en el futuro dentro de la plataforma **EMBox**.
- **Alcance documental importante:**
  - En el informe y la defensa de Seminario el foco es la **investigación, factibilidad y diseño/prototipado funcional del módulo bioacústico** y su futura interoperabilidad con EMBox.
  - **Prohibiciones estrictas de dominio (no negociables):**
    1. **NO es un detector de mentiras** ni emite veredictos automáticos de engaño o veracidad.
    2. **NO implementa un estimador/clasificador de emociones discretas** (`supervised_port` fue eliminado deliberadamente). Todo indicador describe variación bioacústica objetiva (`z-score` respecto de la línea base calmada del propio hablante) para revisión humana.
    3. **NO incluir nombres personales de compañeros ni detalles de equipos externos** en documentación académica ni en los archivos del plugin; hablar en términos arquitectónicos (ej. *"archivo de turnos/diarización verbal `turns_verbal.json`"*, *"plataforma host EMBox y su línea de tiempo"*).

---

## 2. Reglas de Ingeniería e Invariantes del Plugin

Cualquier modificación futura al motor, GUI o adaptador debe preservar estos invariantes:

1. **Trazabilidad y cadena de custodia (`original` vs `eq_derived`):**
   - Cada audio cargado calcula y registra `sha256`, `sample_rate_hz`, `channels`, `duration_ms` y `audio_origin`.
   - Los archivos originales se analizan sin alterarlos (`normalization: "ninguna"`). Si existe un derivado procesado (`eq_derived`), debe registrar `parent_sha256` apuntando al original.
2. **Nunca inventar mediciones (`null`, jamás `0.0`):**
   - Si una ventana no cumple umbral físico de sonoridad o calidad (por ejemplo `f0_median_hz` sin fonación suficiente, o formantes `f1_median_hz`–`f3_median_hz` cuando `voiced_ratio < 0.65`), el campo debe quedar en `null` (`None` en Python), nunca rellenado con `0.0`.
3. **Calibración en estado calmado (`>= 4000 ms`) con estadística robusta:**
   - Como el sujeto puede estar alterado al inicio de una grabación, la línea base se construye desde **uno o más tramos calmados confirmados por el especialista** (duración total mínima `4000 ms`), apoyado por `suggest_calm_windows` (scoring por estabilidad tonal `F0`, `RMS`, `HNR` y razón sonora).
   - Se calcula con **Mediana y MAD** (Desviación Absoluta Mediana) + pisos mínimos de escala (`scale`), evitando sensibilidad a outliers.
4. **Revisión por turnos y contexto previo (`turns_verbal.json`):**
   - El análisis se enfoca en el **sujeto de interés** (`subject_id`, por defecto `SDI_01` cuando hay diarización), manteniendo visible la **pregunta previa / contexto interactivo** y las métricas temporales (`inter_turn_gap_ms`, `intra_speech_pause_count`, `pause_ratio`, `utterance_duration_ms`).
5. **Versionado inmutable de ajustes manuales del especialista:**
   - Si el especialista re-evalúa un segmento (ej. `5000–10000 ms` y luego ajusta a `5000–11000 ms`), `adjust_segment_versioned` **conserva ambas versiones** en historial auditable (`history_log` y versiones del segmento) sin sobrescribir ni borrar la traza anterior.
6. **Registro de entorno sonoro exterior (`ambient_events`):**
   - Permite anotar ruidos externos (canto de aves, golpes, tráfico, música, sirenas) con rango `[start_ms, end_ms]` y etiqueta descriptiva, diferenciándolos explícitamente de las reacciones vocales del sujeto.
7. **Checklist humano SCAnS / CBCA (`SCANS_CBCA_GUIDE`):**
   - Cada candidato/PIN permite al especialista confirmar o descartar con criterio explícito (`confirmado`, `descartado`, `pendiente`), nota técnica y marca SCAnS/CBCA, dejando la decisión 100% en manos humanas.

---

## 3. Familias Bioacústicas e Indicadores Implementados (`engine.py`)

El motor (`embox_bioacustico/engine.py`) extrae **19 características** agrupadas en **5 familias**, más **3 indicadores compuestos normalizados**:

- **5 Familias acústicas:**
  1. `prosodia`: `f0_median_hz`, `f0_mean_hz`, `f0_iqr_st`, `f0_range_st`
  2. `energia`: `rms_dbfs`, `rms_variability_db`
  3. `calidad_voz`: `jitter_local_pct`, `shimmer_local_pct`, `hnr_db`, `cpp_db` (Cepstral Peak Prominence)
  4. `espectral`: `centroid_hz`, `spectral_tilt_db_oct`, `low_high_db`, `low_energy_ratio` (condicionantes y formantes `f1_median_hz`, `f2_median_hz`, `f3_median_hz` habilitados solo con `voiced_ratio >= 0.65`)
  5. `temporal` *(a nivel de turno/interacción)*: `speech_rate_proxy_hz`, `pause_ratio`, `intra_speech_pause_count`, `inter_turn_gap_ms`, `utterance_duration_ms`
- **3 Indicadores compuestos explicables:**
  1. `arousal_z` (activación / excitación acústica relativa a línea base)
  2. `vocal_tension_z` (tensión vocal / perturbación glótica y espectral)
  3. `interactional_fluency_z` (alteración temporal / latencia de respuesta e intra-pausas)
  4. Además de métricas de convergencia entre familias (`convergence_families`, `triggered_families`, `convergence_score`, `quality`).

---

## 4. Estructura del Repositorio

```text
PLUGIN_BIOACUSTICA/
├── README.md
├── CONTEXTO_NOTEBOOK_ANTIGRAVITY.md          # Este documento de contexto y entorno
├── .gitignore                                # Excluye .venv/, salidas/, *.wav, caches
└── EMBox-Bioacustico/
    ├── Preparar_Entorno.cmd                  # Crea .venv, instala requirements.txt y corre pytest
    ├── Iniciar_EMBox_Bioacustico.cmd         # Lanza la GUI de escritorio (PySide6)
    ├── iniciar.py                            # Punto de entrada alternativo
    ├── pyproject.toml                        # Empaquetado editable y script embox-bioacustico
    ├── requirements.txt                      # numpy, scipy, soundfile, praat-parselmouth, PySide6, matplotlib, pytest
    ├── README.md
    ├── data/
    │   └── demo_turns_verbal.json            # Turnos verbales de ejemplo para entrevista demo
    ├── ejemplos_prueba/
    │   └── guason_prueba/                    # Evidencia de prueba real sobre audio cinematográfico
    │       ├── REPORTE_PRUEBA_GUASON.md
    │       ├── resumen_prueba_guason.json
    │       ├── reporte_bioacustico.json
    │       ├── mediciones_ventanas.csv
    │       └── embox_future_contract.json
    ├── embox_bioacustico/
    │   ├── __init__.py                       # Metadatos y versiones de esquema/contrato
    │   ├── __main__.py                       # CLI: gui | demo | analyze
    │   ├── models.py                         # Configuración AnalysisConfig, umbrales, guía SCAnS/CBCA
    │   ├── engine.py                         # DSP/Praat-Parselmouth, línea base, indicadores, versionado
    │   ├── store.py                          # BioacousticSessionStore (persistencia JSON e historial)
    │   ├── embox_adapter.py                  # Exportación CSV/JSON y contrato futuro EMBox
    │   ├── gui.py                            # Viewer especializado PySide6 + Matplotlib
    │   └── demo_data.py                      # Generador de entrevista sintética de demostración
    └── tests/
        ├── test_engine.py
        ├── test_embox_future.py
        └── test_gui_smoke.py
```

---

## 5. Requisitos de Entorno y Comandos Exactos en el Notebook

### 5.1. Prerrequisitos del sistema

- **Sistema operativo probado:** Windows 10 / 11 (compatible también con Linux/macOS usando Python venv estándar).
- **Python:** `>= 3.11` (desarrollado y probado con **Python 3.12.10**).
- **Git:** para `git pull origin main`.
- **FFmpeg (opcional recomendado):** necesario si vas a cargar audios `.mp3`, `.m4a` o video `.mp4`; para `.wav`, `.flac` y `.ogg` funciona nativamente vía `soundfile`/`libsndfile`.
- **Dependencias Python (`requirements.txt`):**
  - `numpy>=1.26,<3.0`
  - `scipy>=1.11`
  - `soundfile>=0.12`
  - `praat-parselmouth>=0.4.4`
  - `PySide6>=6.7`
  - `matplotlib>=3.8`
  - `pytest>=8.0`

### 5.2. Traer cambios e instalar en el notebook (Windows PowerShell)

1. **Actualizar o clonar el repositorio:**
   ```powershell
   git clone https://github.com/Je4nnnn/PLUGIN_BIOACUSTICA.git
   # o si ya lo tienes clonado:
   cd C:\ruta\a\tu\PLUGIN_BIOACUSTICA
   git pull origin main
   ```
2. **Preparar el entorno virtual automáticamente:**
   - Opción rápida (doble clic o terminal): ejecutar `EMBox-Bioacustico\Preparar_Entorno.cmd` (crea `.venv` con `py -3.12 -m venv .venv`, instala `requirements.txt` y corre `pytest -v`).
   - Opción manual en PowerShell:
   ```powershell
   cd .\EMBox-Bioacustico
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\pytest.exe -v
   ```
   *(El suite base consta de 3 archivos de prueba en `tests/`: `test_engine.py`, `test_embox_future.py` y `test_gui_smoke.py`; en la última corrida completa previa a la prueba de audio pasaron `7` tests.)*

### 5.3. Comandos de ejecución (`gui`, `demo`, `analyze`)

Desde `EMBox-Bioacustico` con `.venv` activado o invocando `.\.venv\Scripts\python.exe`:

1. **Abrir el Viewer de escritorio (carga entrevista demo automáticamente):**
   ```powershell
   .\.venv\Scripts\python.exe -m embox_bioacustico gui
   ```
   *(También puedes usar `.\Iniciar_EMBox_Bioacustico.cmd`, o `gui --no-demo` para abrir vacío.)*

2. **Ejecutar flujo demo completo por CLI y generar paquete EMBox futuro:**
   ```powershell
   .\.venv\Scripts\python.exe -m embox_bioacustico demo --out salidas\demo
   ```

3. **Analizar un audio real con tramos de línea base y turnos opcionales:**
   ```powershell
   .\.venv\Scripts\python.exe -m embox_bioacustico analyze `
     --audio "C:\ruta\mi_entrevista.wav" `
     --turns "C:\ruta\turns_verbal.json" `
     --calm-start-ms 4000 `
     --calm-end-ms 10000 `
     --sensitivity media `
     --origin original `
     --out salidas\caso_01
   ```

---

## 6. Resumen de la Prueba de Estrés Realizada (`Guason WAV`)

Antes de subir esta actualización se ejecutó un análisis completo sobre un audio de ejemplo cinematográfico (`El Interrogatorio del Guason Español Latino [MPdQ49bfXMk].wav`, `306027 ms`, `48000 Hz`, `2` canales). Los resultados completos quedaron guardados en `EMBox-Bioacustico/ejemplos_prueba/guason_prueba/` (ver [REPORTE_PRUEBA_GUASON.md](EMBox-Bioacustico/ejemplos_prueba/guason_prueba/REPORTE_PRUEBA_GUASON.md)):

- **Línea base elegida con `suggest_calm_windows`:** `182000–186000 ms` y `189000–193000 ms` (`f0_median_hz` mediana `130.438 Hz`, MAD `4.592 Hz`; `rms_dbfs` mediana `-32.7683 dBFS`, MAD `2.0367 dBFS`).
- **Ventanas procesadas (`2000 ms`, paso `500 ms`):** `612` ventanas totales (`37 ALTA`, `294 MEDIA`, `281 INSUFICIENTE`, `0` ventanas con clipping). Todas las `281` ventanas `INSUFICIENTE` devolvieron `f0_median_hz = null` y los formantes solo se calcularon en las `37` ventanas donde `voiced_ratio >= 0.65`.
- **Candidatos de alerta:** `193` en sensibilidad `media` (`45` con convergencia de `>= 3` familias); pico principal en score `C0126` (`241000–243000 ms`, `score = 20.265`, `F0 = 292.558 Hz`) y pico máximo de F0 en `C0062` (`139000–141000 ms`, `F0 = 346.54 Hz`, `+216 Hz` sobre línea base).
- **Conclusión técnica útil para futuras mejoras:** Sin diarización `turns_verbal.json`, el motor promedia en una sola línea base las voces de dos hablantes distintos y detecta música/ruido de escena (`-15.8547 dBFS` en `298000–300000 ms`, calidad `INSUFICIENTE`), confirmando la necesidad de separar turnos del sujeto de interés y etiquetar eventos ambientales.

---

## 7. Referencias Rápidas para Próximos Pasos en el Notebook

- **Documentos vinculados del proyecto (Google Drive / Docs del estudiante):**
  - Informe 2 (Desarrollo): `https://docs.google.com/document/d/1uAg0Zg1s5JTgeSQf-bFgOKklXWE5bP_VTmFTzkn8tVc/edit`
  - Presentación Entrega 2: `https://docs.google.com/presentation/d/1ITyAbbcULZg2rTnw3traC8kCCRw6X3y7YMmmg9n3Aqs/edit`
- **Sugerencias típicas para continuar trabajo técnico futuro (post-Seminario / Título):**
  1. Integrar filtro automático por rango temporal y `subject_id` en el cálculo del contorno global F0 para reducir latencia en audios largos (>5 min) y evitar mezcla entre hablantes.
  2. Conectar la lectura/escritura del paquete `embox_future_contract.json` (`embox_v05_proyecto/`) contra una instancia real de EMBox.
  3. Probar la herramienta con una entrevista real o semiestructurada acompañada de su archivo `turns_verbal.json`.
