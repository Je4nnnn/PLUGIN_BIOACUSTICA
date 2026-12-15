"""EMBox-Bioacústico — Prototipo de Análisis Bioacústico Explicable (v2.0.0).

Prototipo autónomo (standalone) alineado con el Informe 2 y Presentación de Seminario,
diseñado con una arquitectura desacoplada y contrato JSON versionado para su futura
integración como plugin en la plataforma multicanal EMBox.

Capacidades implementadas:
- 5 familias bioacústicas reproducibles mediante Parselmouth/Praat y SciPy:
  Prosodia (F0), Energía digital (dBFS), Calidad vocal (HNR, CPPS, jitter/shimmer
  condicionados), Espectro/tracto vocal (centroide, pendiente, balance y F1–F3
  condicionados) y Temporalidad/interacción (pausas intra-habla, latencia, velocidad).
- 3 indicadores compuestos explicables (sin estimador ni detector de emociones):
  1. Índice de Convergencia Multivariada.
  2. Índices Exploratorios por Dimensión Vocal + tendencia sostenida en bloques.
  3. Índice de Confiabilidad y Calidad del Segmento (ALTA / MEDIA / INSUFICIENTE).
- Calibración asistida en estado calmado (>= 4000 ms) con Mediana y MAD.
- Foco exclusivo en el sujeto de interés mostrando siempre la pregunta previa.
- Trazabilidad versionada e inmutable de ajustes (ej. 5–10 s -> 5–11 s).
- Preservación del audio original intacto (SHA-256) y anotación de entorno exterior.
- Guía manual de revisión humana basada en SCAnS + CBCA (Aldert Vrij) sin automatizar
  veredictos de mentira ni credibilidad.
- Exportación desacoplada para futura integración con EMBox y compatibilidad EMBOX_LOCAL.
"""

from __future__ import annotations

__version__ = "2.0.0"
PLUGIN_NAME = "EMBox-Bioacústico"
SCHEMA_VERSION = "embox-bioacustico/2.0"
FUTURE_EMBOX_CONTRACT_VERSION = "embox-future-plugin-contract/1.0"
