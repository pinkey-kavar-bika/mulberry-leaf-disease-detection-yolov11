@echo off
echo ================================================================
echo   MULBERRY LEAF DETECTION PROJECT
echo   Quick Setup and Run Script
echo ================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed!
    echo.
    echo Please install Python first:
    echo 1. Go to: https://www.python.org/downloads/
    echo 2. Download Python 3.8 or higher
    echo 3. During installation, CHECK "Add Python to PATH"
    echo 4. Restart your computer
    echo 5. Run this script again
    echo.
    pause
    exit
)

echo [OK] Python is installed!
python --version
echo.

REM Check if we're in the right directory
if not exist "app.py" (
    echo [ERROR] Please run this script from the mulberry_project folder!
    echo.
    echo Current location: %CD%
    echo.
    echo Please:
    echo 1. Open Command Prompt
    echo 2. Navigate to the mulberry_project folder
    echo 3. Run START_HERE.bat again
    echo.
    pause
    exit
)

echo [OK] Project folder found!
echo.

REM Check if dependencies are installed
echo Checking dependencies...
python -c "import torch; import gradio; import ultralytics" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Dependencies not installed. Installing now...
    echo This may take 5-10 minutes...
    echo.
    pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to install dependencies!
        echo Please check your internet connection and try again.
        pause
        exit
    )
    echo.
    echo [OK] Dependencies installed!
) else (
    echo [OK] Dependencies are already installed!
)
echo.

REM Check if models exist
echo Checking trained models...
python -c "from pathlib import Path; mulberry=Path('models/mulberry_detection/weights/best.pt').exists(); health=Path('models/health_classification/weights/best.pt').exists(); print('Mulberry Detection:', 'OK' if mulberry else 'NOT FOUND'); print('Health Classification:', 'OK' if health else 'NOT FOUND')"

python -c "from pathlib import Path; mulberry=Path('models/mulberry_detection/weights/best.pt').exists(); health=Path('models/health_classification/weights/best.pt').exists(); exit(0 if (mulberry and health) else 1)" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [WARNING] Models not found!
    echo.
    echo You have two options:
    echo 1. Train models now (takes 4-6 hours on CPU)
    echo 2. Use the app without models (will show error)
    echo.
    set /p choice="Do you want to train models now? (y/n): "
    if /i "%choice%"=="y" (
        echo.
        echo Starting training process...
        echo This will take several hours. You can close this window.
        echo.
        python scripts/prepare_data.py
        python scripts/train_mulberry_detection.py
        python scripts/train_health_classification.py
        echo.
        echo Training complete! You can now run the app.
        pause
        exit
    )
)
echo.

REM Launch the app
echo ================================================================
echo   LAUNCHING WEB APPLICATION
echo ================================================================
echo.
echo The app will open in your browser automatically.
echo If not, go to: http://127.0.0.1:7860
echo.
echo Press Ctrl+C to stop the app when done.
echo.
pause

python app.py









