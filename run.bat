@echo off
setlocal

set "PROJECT_DIR=%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python bulunamadi. Python 3 kurup PATH'e ekleyin.
    pause
    exit /b 1
)

where npm >nul 2>nul
if errorlevel 1 (
    echo npm bulunamadi. Node.js kurup PATH'e ekleyin.
    pause
    exit /b 1
)

if not exist "%PROJECT_DIR%backend\main.py" (
    echo Backend dosyasi bulunamadi: %PROJECT_DIR%backend\main.py
    pause
    exit /b 1
)

if not exist "%PROJECT_DIR%frontend\package.json" (
    echo Frontend dosyalari bulunamadi: %PROJECT_DIR%frontend
    pause
    exit /b 1
)

python -c "import fastapi, uvicorn, torch, PIL, numpy" >nul 2>nul
if errorlevel 1 (
    echo Python bagimliliklari kuruluyor...
    python -m pip install -r "%PROJECT_DIR%requirements.txt"
    if errorlevel 1 (
        echo Python bagimliliklari kurulamadi.
        pause
        exit /b 1
    )
)

if not exist "%PROJECT_DIR%frontend\node_modules\vite" (
    echo Frontend bagimliliklari kuruluyor...
    pushd "%PROJECT_DIR%frontend"
    call npm install
    if errorlevel 1 (
        popd
        echo Frontend bagimliliklari kurulamadi.
        pause
        exit /b 1
    )
    popd
)

start "Neural Canvas API" /D "%PROJECT_DIR%" cmd /k "python -m uvicorn backend.main:app --reload"
start "Neural Canvas Frontend" /D "%PROJECT_DIR%frontend" cmd /k "npm run dev"

echo Neural Canvas baslatiliyor.
echo Frontend: http://localhost:5173
echo API:      http://localhost:8000

endlocal
