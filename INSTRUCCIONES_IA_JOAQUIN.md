# Instrucciones para la IA de Joaquín — Integración EMBox v3 ↔ `bioacoustic-plugin`

> **Cómo usar este archivo:** pásale este archivo a tu asistente de IA (Antigravity, Cursor, Copilot, Claude, etc.) junto con el repositorio clonado y dile: *"Lee `INSTRUCCIONES_IA_JOAQUIN.md`, levanta el servidor local de `bioacoustic-plugin`, verifica que responda y conéctalo a mi Línea de Tiempo de EMBox v3."*

---

## 1. Contexto rápido del repositorio

Este repositorio contiene el módulo **`bioacoustic-plugin`** (desarrollado por Jean Dupraz en Python 3.12) dentro de la carpeta `./bioacoustic-plugin/`.

Expone un **servidor HTTP REST 100 % local con CORS** en:
- **Base URL API:** `http://127.0.0.1:8765/api/v1/bioacoustic`
- **Consola interactiva web (para probar GET/POST manuales):** `http://127.0.0.1:8765/`

Su propósito es integrarse con la **Línea de Tiempo de EMBox v3 (Joaquín)** y consumir opcionalmente los turnos/hablantes del canal verbal (**Matías**, `turns_verbal.json`) para:
1. Recibir la selección de **línea base en estado calmado** (`1` o múltiples rangos, mínimo `4000 ms` válidos) vía `POST /baseline` sin sobrescribir calibraciones previas (`baseline_version: 1, 2, ...`).
2. Ejecutar el análisis bioacústico de **5 familias** y **4 indicadores compuestos explicables** vía `POST /analyze` según la sensibilidad elegida (`"baja"` | `"media"` | `"alta"`).
3. Soportar ajustes de bordes de alertas/segmentos (`5000–10000 ms → 5000–11000 ms`) y transiciones de estado (`alerta → segmento → pin | descartado`) con **historial inmutable de versiones** y deltas exactos (`POST /segments/adjust`).
4. Registrar sonidos del **entorno acústico exterior** (`POST /ambient-events`) sobre el audio original intacto.
5. Abrir/enfocar el **Viewer Especializado** de escritorio desde la Línea de Tiempo (`POST /viewer/open`).

---

## 2. Pasos exactos que debe ejecutar la IA para instalar y levantar el plugin

### A. En Windows (PowerShell o CMD)

1. Ubicarse en la subcarpeta del plugin:
   ```powershell
   cd bioacoustic-plugin
   ```
2. Crear el entorno virtual Python (recomendado Python 3.12; compatible con 3.11–3.13) e instalar dependencias:
   ```powershell
   py -3.12 -m venv .venv
   # Si no existe py -3.12, usar: python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```
   *(Alternativa de 1 clic en Windows: ejecutar `Preparar_Entorno.cmd`.)*
3. Generar/verificar los archivos de entrevista demostrativa en `data/`:
   ```powershell
   .\.venv\Scripts\python.exe -m bioacoustic_plugin demo
   ```
4. **Levantar el servidor local en puerto `8765`** (elegir una opción):
   - **Opción 1 — Solo servidor HTTP headless con demo precargada (recomendada para desarrollar la Línea de Tiempo):**
     ```powershell
     .\.venv\Scripts\python.exe -m bioacoustic_plugin server --host 127.0.0.1 --port 8765 --preload-demo
     ```
   - **Opción 2 — Interfaz gráfica experta (*Viewer Especializado*) + servidor HTTP en vivo** (cualquier `POST` de la Línea de Tiempo actualiza el *Viewer* al instante y `POST /viewer/open` enfoca la ventana):
     ```powershell
     .\.venv\Scripts\python.exe -m bioacoustic_plugin gui --host 127.0.0.1 --port 8765
     ```

### B. En Linux / macOS

```bash
cd bioacoustic-plugin
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m bioacoustic_plugin demo
python -m bioacoustic_plugin server --host 127.0.0.1 --port 8765 --preload-demo
```

### C. Verificación obligatoria (Smoke Test)

Con el servidor corriendo en `127.0.0.1:8765`, ejecutar desde otra terminal en `bioacoustic-plugin/`:
```powershell
.\.venv\Scripts\python.exe ejemplos_joaquin\probar_integracion_joaquin.py
```
Debe terminar con `[OK] Integración completa EMBox v3 <-> bioacoustic-plugin verificada con éxito.` (código de salida `0`).
También se puede correr la suite completa:
```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## 3. Reglas técnicas obligatorias para la integración en EMBox v3

La IA que conecte el frontend de Joaquín **debe respetar estas 6 reglas**:

1. **Unidad temporal única (`ms` enteros):** todos los intervalos se envían en milisegundos enteros sobre el audio decodificado WAV PCM (`0 ms` = inicio).
   - El servidor acepta tanto `{ "initTimeInMS": 14400, "lengthInMS": 7000 }` como `{ "start_ms": 14400, "end_ms": 21400 }`.
   - El servidor **siempre devuelve los 4 campos** (`initTimeInMS`, `lengthInMS`, `start_ms`, `end_ms`).
2. **CORS listo:** el servidor ya incluye `Access-Control-Allow-Origin: *` y soporta `OPTIONS`, `GET`, `POST`, `PUT`, `PATCH`, `DELETE`. No hace falta proxy en navegador/Electron/Tauri.
3. **Rutas de archivos:** `audio_path` y `turns_verbal_path` aceptan **rutas absolutas del PC** o **rutas relativas a `bioacoustic-plugin/`** (ej. `"data/demo_entrevista_pericial.wav"`).
4. **Valores `null` válidos:** el servidor prohíbe `NaN`/`Infinity` y nunca inventa `0.0`. Si una métrica es `null` (ej. `jitter_local_pct` cuando `voiced_ratio < 0.80`), la UI debe mostrar `"N/D"` o `"—"` (junto a `invalid_reasons[clave]`), nunca `0`.
5. **Convención estricta de estados y colores (revisión humana):**
   - `"alerta"` → **amarillo** (`#F59E0B`) — candidato automático inicial
   - `"segmento"` → **naranja** (`#F97316`) — segmento en revisión por el especialista
   - `"pin"` → **rojo** (`#EF4444`) — Punto de Interés confirmado por humano
   - `"descartado"` → **gris** (`#64748B`) — alerta descartada
6. **Rigor pericial (no inventar etiquetas):** **nunca** renderizar porcentajes de emociones discretas (ej. "80 % miedo") ni etiquetas de "mentira/engaño". Mostrar los indicadores descriptivos reales (`convergence_families`, `arousal_z`, `vocal_tension_z`, `interactional_fluency_z`, `quality`, `summary_for_popover`) y el `previous_context` (pregunta previa).

---

## 4. Contrato completo de Endpoints (`http://127.0.0.1:8765/api/v1/bioacoustic`)

| Método | Endpoint | Uso principal desde EMBox v3 |
|---|---|---|
| `GET` | `/health` | Comprobar si el plugin está encendido (`status: "ok"`). |
| `GET` | `/state` | Snapshot completo actual (audio, línea base vigente, alertas, entorno, conteo de historial). |
| `POST` | `/audio/load` | Cargar un audio (`audio_path`, `audio_origin`: `"original"`\|`"eq_derived"`) y opcionalmente `turns_verbal_path` o `turns_verbal` inline. |
| `POST` | `/baseline/suggest` | Sugerir tramos calmados candidatos (`≥ 4000 ms`) sobre el sujeto de interés. |
| `POST` | `/baseline` | **Definir o cambiar la línea base en estado calmado** (1 o múltiples rangos en `ranges_ms`, suma válida `≥ 4000 ms`). Retorna `baseline_id`, `baseline_version`, `quality`, `baseline_summary` y `history_entry`. |
| `GET` | `/baselines` | Listar todas las versiones de línea base calibradas (`BL-0001`, `BL-0002`, ...). |
| `POST` | `/analyze` | Ejecutar análisis bioacústico (`baseline_id`, `sensitivity`: `"baja"`\|`"media"`\|`"alta"`, `preserve_pitch_preference`). Retorna `alerts[]` listas para pintar en la Línea de Tiempo y popovers. |
| `GET` | `/alerts` | Obtener alertas actuales (filtro opcional `?state=alerta\|segmento\|pin\|descartado`). |
| `POST` | `/segments/adjust` | Cambiar bordes (`new_interval_ms`) y/o estado (`new_state`) de un `candidate_id` con `author` y `reason`. Conserva todas las versiones y retorna `revision_history` con `delta_from_prev`. |
| `POST` | `/segments/manual` | Crear un segmento manual desde una selección libre en la Línea de Tiempo. |
| `GET` | `/segments/{id}` | Detalle completo de una alerta/segmento. |
| `GET` | `/segments/{id}/history` | Historial versionado (`v1`, `v2`, ...) del segmento con deltas. |
| `POST` | `/ambient-events` | Registrar sonido ambiental exterior (`initTimeInMS`, `lengthInMS`, `label`, `source: "original"`, `author`). |
| `GET` | `/ambient-events` | Listar eventos ambientales registrados. |
| `GET` | `/history` | Entradas cronológicas para el modal **`7.1 Historial de cambios`**. |
| `GET` | `/waveform` | Picos de forma de onda, contorno `F0`, `mood_series` y `baseline_ranges_ms` para overlays opcionales. |
| `POST` | `/viewer/open` | Enfocar el *Viewer Especializado* en un `candidate_id` / intervalo `ms` (*start-point*). |
| `POST` | `/export/embox` | Exportar paquete completo JSON/CSV/EMBox a disco. |

---

## 5. Flujo mínimo en TypeScript / JavaScript para conectar la Línea de Tiempo

```ts
const BIO_API = "http://127.0.0.1:8765/api/v1/bioacoustic";

// 1. Verificar disponibilidad al iniciar EMBox v3
const health = await fetch(`${BIO_API}/health`).then(r => r.json());

// 2. Definir / actualizar línea base con 1 o varios rangos seleccionados en la Línea de Tiempo
const blRes = await fetch(`${BIO_API}/baseline`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    project_id: "Entrevistas_2026",
    recording_id: "demo_entrevista_pericial",
    audio_path: "data/demo_entrevista_pericial.wav",
    audio_origin: "original",
    subject_id: "P",
    ranges_ms: [
      { initTimeInMS: 14400, lengthInMS: 7000 }
    ],
    turns_verbal_path: "data/demo_turns_verbal.json",
    author: "Especialista",
    reason: "Tramo calmado seleccionado en línea de tiempo"
  })
});
const baseline = await blRes.json();
if (!blRes.ok) {
  // Códigos 422 controlados:
  // INSUFFICIENT_DURATION | NOT_SUBJECT_OF_INTEREST | CLIPPING_DETECTED | NO_VOICED_FRAMES
  // Mostrar baseline.message en toast/modal al usuario
  throw new Error(`${baseline.error_code}: ${baseline.message}`);
}

// 3. Analizar el audio con la línea base recién calibrada y la sensibilidad elegida
const analysis = await fetch(`${BIO_API}/analyze`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    baseline_id: baseline.baseline_id,
    sensitivity: "media", // "baja" | "media" | "alta"
    preserve_pitch_preference: true
  })
}).then(r => r.json());

// analysis.alerts contiene los eventos para pintar en la pista de audio:
// { candidate_id, state, color, initTimeInMS, lengthInMS, start_ms, end_ms,
//   previous_context, indicators, summary_for_popover, revision_version }

// 4. Cuando el usuario redimensiona una alerta/segmento o cambia su estado (alerta -> segmento -> pin)
const adjusted = await fetch(`${BIO_API}/segments/adjust`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    candidate_id: analysis.alerts[0].candidate_id,
    new_interval_ms: { initTimeInMS: 5000, lengthInMS: 6000 },
    new_state: "segmento",
    author: "Especialista",
    reason: "Ajuste de bordes en línea de tiempo"
  })
}).then(r => r.json());
// adjusted.revision_history conserva v1 y v2 con delta_from_prev

// 5. Abrir el Viewer Especializado al hacer clic en "Ver detalle"
await fetch(`${BIO_API}/viewer/open`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    candidate_id: analysis.alerts[0].candidate_id,
    initTimeInMS: analysis.alerts[0].initTimeInMS,
    lengthInMS: analysis.alerts[0].lengthInMS
  })
});
```

---

## 6. Archivos de referencia adicionales dentro de `bioacoustic-plugin/`

- `GUIA_INTEGRACION_JOAQUIN.md` — Guía humana rápida con ejemplos `fetch`.
- `ejemplos_joaquin/01_post_baseline.json` .. `04_post_ambient_event.json` — Payloads JSON listos.
- `ejemplos_joaquin/probar_integracion_joaquin.py` — Cliente de prueba automatizado contra los 9 pasos principales.
- `data/demo_entrevista_pericial.wav` y `data/demo_turns_verbal.json` — Entrevista sintética de 36 s con inicio alterado (`T02`), tramo calmado (`T04`), reacción tras pregunta crítica (`T06`) y sonido ambiental exterior (`33–34,8 s`).
