#!/bin/bash
echo "Setting up Local RAG Environment..."

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo "Python 3 is not installed. Please install Python 3.11+ and try again."
    exit 1
fi

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate venv
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Check for Ollama
if ! command -v ollama &> /dev/null; then
    echo "Ollama not found. Please install Ollama from https://ollama.com/"
    echo "After installing, run 'ollama pull gemini-3-pro' (or your preferred model)"
else
    echo "Ollama found."
    echo "Pulling default model gemini-3-pro..."
    ollama pull gemini-3-pro
    ollama pull llama3.1:8b
fi

echo "Setup complete!"
echo "To run the app, use: ./run.sh"
