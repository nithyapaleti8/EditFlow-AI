#!/bin/bash
set -e

echo "--- 🔒 SECURE LOADER STARTED (RENDER MODE) ---"

# --- 1. SETUP GOOGLE CREDENTIALS ---
echo "Step 1: Injecting Google Credentials..."
if [ -n "$GCP_SERVICE_ACCOUNT" ]; then
    # Write to file
    echo "$GCP_SERVICE_ACCOUNT" > service_account.json
    export GOOGLE_APPLICATION_CREDENTIALS="$(pwd)/service_account.json"
    
    # Validation Check
    if [ -s "service_account.json" ]; then
        echo "✅ service_account.json created."
    else
        echo "❌ ERROR: service_account.json is empty!"
        exit 1
    fi
else
    echo "⚠️ Warning: GCP_SERVICE_ACCOUNT secret is missing. Cloud features may fail."
fi

# --- 2. START APPLICATION ---
echo "Step 2: Starting Application..."
# Render provides a PORT env var. Default to 7860 if not set.
APP_PORT=${PORT:-7860}
echo "🚀 Launching Gunicorn on port $APP_PORT..."
# MEMORY FIX: Use 1 worker for Render Free Tier (512MB RAM limit)
exec python -m gunicorn -w 1 -b 0.0.0.0:$APP_PORT --timeout 600 --log-level debug --access-logfile - --error-logfile - main_app:app