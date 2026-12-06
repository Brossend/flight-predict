"""Accepted inference rejects modified preprocessing and model payloads before Spark."""

import json
from hashlib import sha256

import pytest

from flight_predict.features import fingerprint
from flight_predict.release import RELEASE_ID, compute_release_fingerprint, verify_inference_files


@pytest.mark.parametrize(("changed", "message"), [
    ("release", "accepted checkpoint"), ("preprocessor", "Preprocessor inventory"),
    ("model", "Model inventory"),
])
def test_inference_checks_payload(tmp_path, changed, message):
    gold = tmp_path / "gold"
    models = tmp_path / "models"
    paths = {
        "release": tmp_path / "release_manifest.json",
        "preprocessor": gold / "_preprocessor" / "parameters.json",
        "model": models / "lr" / "model" / "metadata",
        "metadata": tmp_path / "gold.json",
        "checkpoint": tmp_path / "trusted.json",
    }
    for item in paths.values():
        item.parent.mkdir(parents=True, exist_ok=True)
    payload = b"accepted file"
    checksum = sha256(payload).hexdigest()
    paths["preprocessor"].write_bytes(payload)
    paths["model"].write_bytes(payload)
    metadata = {"pipeline_files": {"parameters.json": checksum}}
    manifest = {"release_id": RELEASE_ID, "fp006_experiment_id": "lr",
                "gold_fingerprint": fingerprint(metadata),
                "model_files": {"metadata": {"sha256": checksum, "bytes": len(payload)}}}
    manifest["config_fingerprint"] = compute_release_fingerprint(manifest)
    paths["metadata"].write_text(json.dumps(metadata), encoding="utf-8")
    paths["release"].write_text(json.dumps(manifest), encoding="utf-8")
    paths["checkpoint"].write_text(json.dumps({
        "release_id": RELEASE_ID, "config_fingerprint": manifest["config_fingerprint"],
        "release_manifest_sha256": sha256(paths["release"].read_bytes()).hexdigest(),
    }), encoding="utf-8")

    def verify():
        return verify_inference_files(paths["release"], gold_path=gold, models_root=models,
                                      gold_metadata=paths["metadata"], trusted_checkpoint=paths["checkpoint"])

    assert verify() == manifest
    with paths[changed].open("ab") as file:
        file.write(b" ")
    with pytest.raises(ValueError, match=message):
        verify()
