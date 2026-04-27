#!/usr/bin/env bash
# ─── Start the Flask backend server ─────────────────────────────────────────
# Usage: ./start_server.sh
# ────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT="${PORT:-5000}"

# Activate virtual environment
source .venv/bin/activate

# Install dependencies
echo "📦 Checking dependencies..."
pip install -r requirements.txt

echo ""
echo "══════════════════════════════════════════════════════"
echo "  🚀 Starting Flask backend server"
echo "  📡 Backend API:  http://127.0.0.1:${PORT}"
echo "  🌐 Website:      http://127.0.0.1:${PORT}"
echo "══════════════════════════════════════════════════════"
echo ""

python app.py
