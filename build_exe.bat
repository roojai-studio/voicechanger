@echo off
cd /d "%~dp0"
title Build Roojai Voice

echo [1/4] Creating environment...
set PY=venv\Scripts\python.exe
set "DIRECT=%LocalAppData%\Programs\Python\Python311\python.exe"
if exist %PY% goto ready
if exist venv rmdir /s /q venv

call :makevenv && goto ready

echo Python 3.11 not found. Installing it now...
py install 3.11
call :makevenv && goto ready

winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements
call :makevenv && goto ready

echo [ERROR] Could not set up Python 3.11.
echo Install "Windows installer (64-bit)" of Python 3.11 from python.org, then run this again.
pause
exit /b 1

:makevenv
py -3.11 -m venv venv >nul 2>nul
if exist %PY% exit /b 0
if exist "%DIRECT%" "%DIRECT%" -m venv venv
if exist %PY% exit /b 0
exit /b 1

:ready
echo [2/4] Installing packages (large download, please wait)...
%PY% -m pip install --upgrade pip
%PY% -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto fail
%PY% -m pip install numpy onnx onnxruntime-directml sounddevice soxr pyworld keyboard pyinstaller || goto fail

echo [3/4] Building exe...
rem keep voice models that are already in the old build
if exist dist\VoiceChanger\models xcopy /e /i /y dist\VoiceChanger\models models >nul
if exist dist\RoojaiVoice\models xcopy /e /i /y dist\RoojaiVoice\models models >nul
%PY% -m PyInstaller --noconfirm --onedir --windowed --name RoojaiVoice --collect-all onnxruntime --collect-all sounddevice --collect-all _sounddevice_data --collect-submodules infer --hidden-import convert --collect-all torch app.py || goto fail

echo [4/4] Downloading voice feature models (about 670 MB)...
set OUT=dist\RoojaiVoice
if not exist assets mkdir assets
if not exist "%OUT%\models" mkdir "%OUT%\models"
set URL=https://huggingface.co/NaruseMioShirakana/MoeSS-SUBModel/resolve/main
for %%F in (vec-768-layer-12.onnx vec-256-layer-9.onnx) do (
    if not exist "assets\%%F" (
        curl -L --fail -o "assets\%%F.part" "%URL%/%%F" || goto fail
        ren "assets\%%F.part" "%%F"
    )
)
xcopy /e /i /y assets "%OUT%\assets" >nul
if exist models xcopy /e /i /y models "%OUT%\models" >nul
copy /y LICENSE_RVC.txt "%OUT%" >nul

echo.
echo DONE! Put your .pth files in %OUT%\models and run %OUT%\RoojaiVoice.exe
pause
exit /b 0

:fail
echo [ERROR] Build failed. See messages above.
pause
exit /b 1
