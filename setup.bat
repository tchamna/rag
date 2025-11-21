@echo off
echo Setting up Local RAG Environment...

:: Check for Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Python is not installed. Please install Python 3.11+ and try again.
    pause
    exit /b
)

:: Create virtual environment
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

:: Activate venv
call venv\Scripts\activate

:: Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

:: Check for Ollama
where ollama >nul 2>&1
if %errorlevel% neq 0 (
    echo Ollama not found. Please install Ollama from https://ollama.com/
    echo After installing, run 'ollama pull gemma3' (or your preferred model)
) else (
    echo Ollama found.
    echo Pulling default model gemma3...
    ollama pull gemma3
    ollama pull deepseek-r1
)

echo Setup complete!
echo To run the app, use: run.bat
pause
