#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime_dir=${FLIGHT_PREDICT_RUNTIME:-"$HOME/.local/share/flight-predict"}
uv_version=0.13.7
python_version=3.11.18
java_release='17.0.21.1+2'
uv_dir="$runtime_dir/uv-$uv_version"
java_dir="$runtime_dir/temurin-$java_release"

mkdir -p "$runtime_dir"
download_dir=$(mktemp -d "$runtime_dir/setup.XXXXXXXX")
trap 'rm -f -- "$download_dir/uv.tar.gz" "$download_dir/java.tar.gz"; rmdir -- "$download_dir"' EXIT

if [[ ! -x "$uv_dir/uv" ]]; then
    curl --fail --location --silent --show-error \
        "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-x86_64-unknown-linux-gnu.tar.gz" \
        -o "$download_dir/uv.tar.gz"
    printf '%s  %s\n' 'c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83' \
        "$download_dir/uv.tar.gz" | sha256sum --check
    mkdir -p "$uv_dir"
    tar -xzf "$download_dir/uv.tar.gz" -C "$uv_dir" --strip-components=1
fi

if [[ ! -x "$java_dir/bin/java" ]]; then
    curl --fail --location --silent --show-error \
        'https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.21.1%2B2/OpenJDK17U-jre_x64_linux_hotspot_17.0.21.1_2.tar.gz' \
        -o "$download_dir/java.tar.gz"
    printf '%s  %s\n' '5a092a0bc21de4c3d855480edd7945be9cfe157b38cdb84dac280511893bb009' \
        "$download_dir/java.tar.gz" | sha256sum --check
    mkdir -p "$java_dir"
    tar -xzf "$download_dir/java.tar.gz" -C "$java_dir" --strip-components=1
fi

export UV_CACHE_DIR="$runtime_dir/cache"
export UV_PYTHON_INSTALL_DIR="$runtime_dir/python"
uv="$uv_dir/uv"
venv_python="$runtime_dir/.venv/bin/python"
"$uv" python install --no-bin "$python_version"
if [[ ! -x "$venv_python" ]]; then
    "$uv" venv --managed-python --python "$python_version" "$runtime_dir/.venv"
fi
"$uv" pip sync --python "$venv_python" "$repo_root/requirements.txt"
"$uv" pip install --python "$venv_python" --no-deps --no-build-isolation --editable "$repo_root"
"$uv" pip check --python "$venv_python"
