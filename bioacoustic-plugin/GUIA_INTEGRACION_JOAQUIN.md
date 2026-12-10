# Guía Rápida de Integración — EMBox v3 (Joaquín) ↔ `bioacoustic-plugin` (Jean)

**Base URL:** `http://127.0.0.1:8765/api/v1/bioacoustic`  
**Consola interactiva en navegador:** `http://127.0.0.1:8765/`  
**CORS:** Habilitado (`Access-Control-Allow-Origin: *`, `GET, POST, PUT, PATCH, DELETE, OPTIONS`, `Content-Type: application/json`).  
**Privacidad:** Escucha **únicamente** en `127.0.0.1` (100 % local, sin nube).

---

## 1. Cómo levantarlo en 1 paso

1. Si es la primera vez en tu equipo: ejecuta **`Preparar_Entorno.cmd`** (crea `.venv`, instala dependencias y genera la entrevista demo en `data/`).
2. Para probar **con la interfaz gráfica del experto + servidor HTTP activo en vivo**: ejecuta **`Iniciar_Plugin.cmd`** (cualquier `POST` que mandes desde tu Línea de Tiempo actualiza el *Viewer* en tiempo real).
3. Para probar **solo el servidor HTTP (headless)** con el audio demo precargado: ejecuta **`Iniciar_Servidor_Solo_API.cmd`**.
4. Puedes abrir `http://127.0.0.1:8765/` en tu navegador para probar los `GET`/`POST` visualmente, o correr el cliente de prueba automático:
   ```powershell
   .\.venv\Scripts\python.exe ejemplos_joaquin\probar_integracion_joaquin.py
   ```

---

## 2. Regla temporal única

Todos los intervalos se expresan en **milisegundos enteros** sobre el audio decodificado WAV PCM con origen en `0 ms`:
- Puedes enviar **`{ "initTimeInMS": 14400, "lengthInMS": 7000 }`** o **`{ "start_ms": 14400, "end_ms": 21400 }`** (ambos son aceptados y validados).
- El servidor **siempre responde con los cuatro campos**: `initTimeInMS`, `lengthInMS`, `start_ms` y `end_ms`.
- Nunca hay `NaN`, `Infinity` ni `0.0` inventados: cualquier medición inválida llega como `null` con su motivo explícito.

---

## 3. Endpoints disponibles (GET y POST)

| Método | Ruta (relativa a `/api/v1/bioacoustic`) | Qué hace |
|---|---|---|
| `GET` | `/health` | Verifica si el servidor del plugin está activo y sus capacidades. |
| `GET` | `/state` | Devuelve el estado completo actual (audio, línea base vigente, alertas, entorno, historial). |
| `POST` | `/audio/load` | Carga un archivo de audio (`audio_path`, `audio_origin`: `"original"`/`"eq_derived"`) y opcionalmente `turns_verbal_path`. |
| `POST` | `/baseline/suggest` | Asistente de calibración: sugiere tramos estables/calmados (`≥ 4000 ms`) del sujeto de interés. |
| `POST` | `/baseline` | **Define o cambia la línea base en estado calmado** (soporta 1 o múltiples rangos; suma válida `≥ 4000 ms`; incrementa `baseline_version` sin sobrescribir). |
| `GET` | `/baselines` | Lista todas las versiones de línea base calibradas (`BL-0001`, `BL-0002`, ...). |
| `POST` | `/analyze` | Ejecuta el análisis bioacústico (5 familias + 4 indicadores compuestos) con `baseline_id` y `sensitivity` (`"baja"` \| `"media"` \| `"alta"`). |
| `GET` | `/alerts` | Devuelve las alertas/segmentos/PINs vigentes (soporta `?state=alerta\|segmento\|pin\|descartado`). |
| `POST` | `/segments/adjust` | Ajusta intervalo (ej. `5000–10000 ms → 5000–11000 ms`) y/o estado (`alerta → segmento → pin \| descartado`) guardando **nueva versión** + `delta_from_prev`. |
| `POST` | `/segments/manual` | Crea un segmento manual aunque el sistema no haya generado alerta. |
| `GET` | `/segments/{candidate_id}` | Detalle completo de una alerta/segmento. |
| `GET` | `/segments/{candidate_id}/history` | Historial inmutable completo de versiones (`v1`, `v2`, ...) con deltas exactos. |
| `POST` | `/ambient-events` | Registra un sonido ambiental exterior (ej. canto de ave) sobre el audio original intacto. |
| `GET` | `/ambient-events` | Lista los eventos ambientales registrados. |
| `GET` | `/history` | Alimenta el modal `7.1 Historial de cambios` de EMBox v3. |
| `GET` | `/waveform` | Devuelve envolvente de onda, contorno `F0`, tendencia de estado de ánimo y rangos de línea base para overlays en la línea de tiempo. |
| `POST` | `/viewer/open` | Enfoca el *Viewer Especializado* directamente en el `candidate_id` / intervalo solicitado (*start-point*). |
| `POST` | `/export/embox` | Exporta `reporte_bioacustico.json`, `mediciones_ventanas.csv`, `embox_v3_timeline.json` y proyecto `EMBox v0.5`. |

---

## 4. Ejemplos listos en JavaScript (`fetch`) para tu Línea de Tiempo

### A. Definir o cambiar la línea base con la selección de tu Línea de Tiempo (`POST /baseline`)
```js
const res = await fetch("http://127.0.0.1:8765/api/v1/bioacoustic/baseline", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    project_id: "Entrevistas_2026_Demo",
    recording_id: "demo_entrevista_pericial",
    audio_path: "data/demo_entrevista_pericial.wav", // acepta rutas relativas al repo o rutas absolutas del PC
    audio_origin: "original",
    subject_id: "P",
    ranges_ms: [
      { initTimeInMS: 14400, lengthInMS: 7000 }
    ],
    turns_verbal_path: "data/demo_turns_verbal.json",
    author: "María González",
    reason: "Tramo calmado seleccionado manualmente en línea de tiempo"
  })
});
const baseline = await res.json();
// HTTP 200 -> { status: "calibrated", baseline_id: "BL-0001", baseline_version: 1, quality: "ALTA", baseline_summary: {...}, history_entry: {...} }
// HTTP 422 -> { status: "rejected", error_code: "INSUFFICIENT_DURATION" | "NOT_SUBJECT_OF_INTEREST" | "CLIPPING_DETECTED" | "NO_VOICED_FRAMES", message: "..." }
```

### B. Analizar el audio con la línea base y sensibilidad (`POST /analyze`)
```js
const res = await fetch("http://127.0.0.1:8765/api/v1/bioacoustic/analyze", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    baseline_id: baseline.baseline_id,
    sensitivity: "media", // "baja" | "media" | "alta"
    preserve_pitch_preference: true
  })
});
const analysis = await res.json();
// analysis.alerts -> [{ candidate_id, state: "alerta", color: "amarillo", initTimeInMS, lengthInMS, start_ms, end_ms, previous_context, indicators, summary_for_popover, revision_version }]
```

### C. Ajustar bordes de un segmento conservando versiones (`POST /segments/adjust`)
```js
const res = await fetch("http://127.0.0.1:8765/api/v1/bioacoustic/segments/adjust", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    candidate_id: analysis.alerts[0].candidate_id,
    new_interval_ms: { initTimeInMS: 25700, lengthInMS: 6500 },
    new_state: "segmento", // "alerta" | "segmento" | "pin" | "descartado"
    author: "María González",
    reason: "Ampliación del segmento para incluir pausa intra-turno y cierre"
  })
});
const updated = await res.json();
// updated.revision_history -> [v1, v2] con delta_from_prev exacto
```

### D. Abrir el *Viewer Especializado* desde una alerta en tu Línea de Tiempo (`POST /viewer/open`)
```js
await fetch("http://127.0.0.1:8765/api/v1/bioacoustic/viewer/open", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    candidate_id: "C0001",
    initTimeInMS: 25700,
    lengthInMS: 5500
  })
});
```
