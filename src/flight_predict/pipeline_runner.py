"""Isolated subprocess execution and preflight resource guards for pipeline stages."""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from flight_predict.ingestion import GIB, require_space
from flight_predict.pipeline_config import ResolvedPipelineConfig
from flight_predict.train import available_memory


def check_stage_resources(cfg: ResolvedPipelineConfig, target_dir: Path) -> dict:
    """Verify physical disk reserve (>= 15 GiB) and WSL available memory before starting a stage."""
    target_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = require_space(
        target_dir,
        0,
        cfg.min_free_disk_bytes,
        cfg.physical_volume,
    )
    mem_bytes = available_memory()
    if mem_bytes < cfg.min_available_memory_bytes:
        raise RuntimeError(
            f"Available memory {mem_bytes} B below configured floor {cfg.min_available_memory_bytes} B"
        )
    return {
        "free_disk_bytes": free_bytes,
        "available_memory_bytes": mem_bytes,
        "logical_cpus": os.cpu_count(),
    }


def spark_env_for_profile(cfg: ResolvedPipelineConfig, profile_name: str | None) -> dict[str, str]:
    """Build isolated JVM/Spark environment variables for a stage profile."""
    env = dict(os.environ)
    env.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    if profile_name is None:
        return env
    profile = cfg.resolved["spark_profiles"][profile_name]
    env["FLIGHT_PREDICT_SPARK_THREADS"] = str(profile["threads"])
    env["FLIGHT_PREDICT_SPARK_DRIVER_MEMORY"] = str(profile["driver_memory"])
    env["FLIGHT_PREDICT_SPARK_SHUFFLE_PARTITIONS"] = str(profile["shuffle_partitions"])
    env["FLIGHT_PREDICT_SPARK_PARQUET_CODEC"] = str(profile["parquet_codec"])
    return env


def run_module_subprocess(
    module: str,
    args: list[str],
    *,
    cfg: ResolvedPipelineConfig,
    spark_profile: str | None,
    work_dir: Path,
    timeout_seconds: int | None = None,
) -> dict:
    """Execute an existing flight_predict CLI module in an isolated child process."""
    started = time.perf_counter()
    pre_resources = check_stage_resources(cfg, work_dir)
    env = spark_env_for_profile(cfg, spark_profile)
    timeout = timeout_seconds or int(cfg.resolved["resources"]["max_stage_seconds"])

    with tempfile.TemporaryDirectory(prefix=f"pipeline-{module.split('.')[-1]}-", dir=work_dir) as tmp_dir:
        if spark_profile is not None:
            env["FLIGHT_PREDICT_SPARK_TEMP_DIR"] = str(Path(tmp_dir) / "spark")
        cmd = [sys.executable, "-m", module, *args]
        completed = subprocess.run(
            cmd,
            cwd=str(cfg.root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        elapsed = round(time.perf_counter() - started, 4)
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout)[-2000:]
            raise RuntimeError(
                f"Subprocess {' '.join(cmd)} failed with exit code {completed.returncode}: {tail}"
            )
    return {
        "command": [sys.executable, "-m", module, *args],
        "returncode": 0,
        "elapsed_seconds": elapsed,
        "preflight": pre_resources,
    }
