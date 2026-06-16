#!/bin/bash

echo "Starting Loremaster Infrastructure..."

# 1. Boot the backing database silently
docker compose up -d

# 2. Check if the virtual environment exists. If not, build it automatically.
if [ ! -d ".venv" ]; then
    echo "First time setup detected. Compiling virtual environment..."
    python3 -m venv .venv
fi

# 3. Activate the environment
source .venv/bin/activate

# 4. Ensure dependencies are perfectly synced
echo "Verifying Python dependencies..."
pip install -r requirements.txt -q

# 5. Launch the application
echo "Environment secure. Launching interface..."
python main.py