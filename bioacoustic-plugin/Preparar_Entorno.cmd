@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo   bioacoustic-plugin (EMBox v3) - Preparar Entorno Python
echo ============================================================
py -3.12 -m venv .venv
if errorlevel 1 (
    echo [Aviso] No se encontro py -3.12; intentando con python del sistema...
    python -m venv .venv
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\pip.exe" install -r requirements.txt
".venv\Scripts\python.exe" -m bioacoustic_plugin demo
echo.
echo [OK] Entorno listo. Use Iniciar_Plugin.cmd o Iniciar_Servidor_Solo_API.cmd
pause
