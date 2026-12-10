@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No se encontro .venv. Ejecute primero Preparar_Entorno.cmd
    pause
    exit /b 1
)
echo Iniciando servidor HTTP local para integracion con Linea de Tiempo (Joaquin)...
".venv\Scripts\python.exe" -m bioacoustic_plugin server --host 127.0.0.1 --port 8765 --preload-demo
pause
