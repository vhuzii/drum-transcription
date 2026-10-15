"""Checkpoint save / load and experiment metadata."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml

LOGGER = logging.getLogger(__name__)


def make_run_dir(experiment_name: str, root: str | Path = "runs") -> Path:
    """Create ``runs/<name>_<YYYY-MM-DD_HHMMSS>/``."""
    stamp = datetime.now(UTC).astimezone().strftime("%Y-%m-%d_%H%M%S")
    path = Path(root) / f"{experiment_name}_{stamp}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "plots").mkdir(exist_ok=True)
    return path


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    metrics: dict[str, Any],
    config: dict[str, Any],
    class_thresholds: dict[str, float],
    class_names: list[str],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save a full training checkpoint."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "metrics": metrics,
        "config": config,
        "class_thresholds": class_thresholds,
        "class_names": class_names,
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, out)
    LOGGER.info("Saved checkpoint %s", out)
    return out


def load_checkpoint(path: str | Path, map_location: str | None = None) -> dict[str, Any]:
    """Load a checkpoint dictionary."""
    return torch.load(path, map_location=map_location or "cpu", weights_only=False)


def write_experiment_metadata(
    run_dir: Path,
    *,
    config: dict[str, Any],
    device: str,
    manifests: dict[str, str],
    seed: int,
) -> None:
    """Write config.yaml and environment metadata for reproducibility."""
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    meta = {
        "seed": seed,
        "device": device,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "manifests": manifests,
        "git_commit": _git_commit_hash(),
        "created_at": datetime.now(UTC).isoformat(),
    }
    (run_dir / "environment.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def save_json(path: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def _git_commit_hash() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return None
