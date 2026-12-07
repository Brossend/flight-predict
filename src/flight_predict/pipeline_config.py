"""Centralized configuration loading, validation, and canonical fingerprinting for the pipeline."""

import json
from dataclasses import dataclass
from pathlib import Path

from flight_predict.features import SPLITS, VERSION, fingerprint
from flight_predict.schema import SCHEMA_VERSION


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class ResolvedPipelineConfig:
    """Validated, resolved pipeline configuration with canonical SHA-256 digest."""

    raw: dict
    training_config: dict
    resolved: dict
    config_fingerprint: str
    root: Path

    def path(self, key: str) -> Path:
        value = Path(self.resolved["paths"][key])
        return value if value.is_absolute() else (self.root / value).resolve()

    @property
    def active_release_id(self) -> str:
        return self.resolved["active_release_id"]

    @property
    def physical_volume(self) -> Path | None:
        vol = self.resolved["resources"].get("physical_volume")
        return Path(vol) if vol else None

    @property
    def min_free_disk_bytes(self) -> int:
        return int(self.resolved["resources"]["min_free_disk_gib"]) * (2**30)

    @property
    def min_available_memory_bytes(self) -> int:
        return int(self.resolved["resources"]["min_available_memory_mib"]) * (2**20)


def resolve_pipeline_config(
    config_path: Path = Path("configs/pipeline.json"),
    *,
    root: Path | None = None,
    path_overrides: dict[str, str | Path] | None = None,
    config_overrides: dict | None = None,
) -> ResolvedPipelineConfig:
    """Load pipeline config, resolve training_config_ref without duplicating parameters, and hash it."""
    base_root = (root or Path.cwd()).resolve()
    cfg_path = config_path if config_path.is_absolute() else (base_root / config_path).resolve()
    raw = _read_json(cfg_path)

    train_ref = Path(raw["training_config_ref"])
    train_path = train_ref if train_ref.is_absolute() else (base_root / train_ref).resolve()
    training_config = _read_json(train_path)

    trusted_checkpoint = None
    trusted_ref = raw.get("trusted_release_checkpoint_ref")
    if trusted_ref:
        trusted_path = Path(trusted_ref)
        resolved_trusted = trusted_path if trusted_path.is_absolute() else (base_root / trusted_path).resolve()
        if resolved_trusted.is_file():
            trusted_checkpoint = _read_json(resolved_trusted)

    if int(raw["seed"]) != int(training_config["seed"]):
        raise ValueError(
            f"Pipeline seed ({raw['seed']}) conflicts with training config seed ({training_config['seed']})"
        )
    if raw["schemas"]["silver_version"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported silver schema version: {raw['schemas']['silver_version']}")
    if raw["schemas"]["feature_version"] != VERSION:
        raise ValueError(f"Unsupported feature schema version: {raw['schemas']['feature_version']}")
    for split_name, bounds in SPLITS.items():
        if tuple(raw["splits"][split_name]) != bounds:
            raise ValueError(f"Split bounds for {split_name} differ from feature dataset contract: {bounds}")

    resolved = json.loads(json.dumps(raw))
    resolved["training_config"] = training_config
    if trusted_checkpoint is not None:
        resolved["trusted_release_checkpoint"] = trusted_checkpoint
    if path_overrides:
        for key, value in path_overrides.items():
            resolved["paths"][key] = str(value)
    if config_overrides:
        for key, value in config_overrides.items():
            if isinstance(value, dict) and isinstance(resolved.get(key), dict):
                resolved[key].update(value)
            else:
                resolved[key] = value

    digest = fingerprint(resolved)
    return ResolvedPipelineConfig(
        raw=raw,
        training_config=training_config,
        resolved=resolved,
        config_fingerprint=digest,
        root=base_root,
    )
