#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
runtime_dir=${FLIGHT_PREDICT_RUNTIME:-"$HOME/.local/share/flight-predict"}
export JAVA_HOME="$runtime_dir/temurin-17.0.21.1+2"
export PATH="$JAVA_HOME/bin:$PATH"
export PYSPARK_PYTHON="$runtime_dir/.venv/bin/python"
export SPARK_LOCAL_IP=127.0.0.1
exec "$PYSPARK_PYTHON" -m streamlit run dashboard/app.py --server.headless true "$@"
