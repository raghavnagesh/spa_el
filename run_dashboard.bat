@echo off
setlocal
cd /d "%~dp0frontend"
if not exist node_modules (
    echo Installing dashboard dependencies...
    call npm install
    if errorlevel 1 (
        echo Dashboard dependency installation failed.
        pause
        exit /b 1
    )
)
echo Starting Adaptive Stream Lab at http://localhost:3000
call npm run dev -- --hostname 127.0.0.1
if errorlevel 1 (
    echo Dashboard stopped with an error.
    pause
)
