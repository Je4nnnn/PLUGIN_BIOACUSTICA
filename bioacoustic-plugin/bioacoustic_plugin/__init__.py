"""bioacoustic-plugin — Módulo de Análisis Bioacústico Especializado para EMBox.

Implementa:
- Extracción reproducible de 5 familias bioacústicas (prosodia, energía digital,
  calidad vocal con CPP/HNR/jitter-shimmer condicionados, espectro y temporalidad/pausas).
- 4 indicadores compuestos explicables (convergencia multivariada, índices exploratorios
  por dimensión vocal, confiabilidad/calidad del segmento y puerto opcional supervisado).
- Calibración asistida de línea base en estado calmado (1 o múltiples rangos >= 4000 ms).
- Correlación con turnos verbales de Matías (sujeto de interés + pregunta previa + latencia/velocidad).
- Trazabilidad versionada de ajustes de intervalos (ej. 5-10 s -> 5-11 s) sin sobrescritura.
- Registro de eventos de entorno acústico exterior sobre audio original intacto.
- Servidor HTTP local (127.0.0.1:8765) con CORS para la Línea de Tiempo de EMBox v3 (Joaquín).
- Viewer Especializado de escritorio (PySide6 + Matplotlib) y exportador EMBox.

Principio rector: herramienta de apoyo bioacústico trazable para especialistas humanos.
No constituye un detector automático de mentiras, engaño ni un diagnóstico emocional.
"""

from __future__ import annotations

__version__ = "1.0.0"
PLUGIN_NAME = "bioacoustic-plugin"
API_PREFIX = "/api/v1/bioacoustic"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
