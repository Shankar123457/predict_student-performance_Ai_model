#!/usr/bin/env bash
# ─── Start the server and open the website in the browser ───────────────────
# Usage: ./start_website.sh
# ────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT="${PORT:-5000}"
URL="http://127.0.0.1:${PORT}"

# Activate virtual environment
source .venv/bin/activate

# Install dependencies
echo "📦 Checking dependencies..."
pip install -r requirements.txt

echo ""
echo "══════════════════════════════════════════════════════"
echo "  🚀 Starting Student Grade Prediction Platform"
echo "  🌐 Website:      ${URL}"
echo "  📡 API Docs:     ${URL}/api/benchmark"
echo "══════════════════════════════════════════════════════"
echo ""

# Start server in background
python app.py &
SERVER_PID=$!

# Wait for server to become available
echo "⏳ Waiting for server to start..."
for i in $(seq 1 30); do
  if curl -s "${URL}" > /dev/null 2>&1; then
    echo "✅ Server is running!"
    echo ""
    echo "  🔗 Open in browser: ${URL}"
    echo ""
    if command -v xdg-open &> /dev/null; then
      xdg-open "${URL}" 2>/dev/null &
    elif command -v open &> /dev/null; then
      open "${URL}" 2>/dev/null &
    fi
    break
  fi
  sleep 1
done

# Bring server back to foreground so Ctrl+C stops it
wait $SERVER_PID
