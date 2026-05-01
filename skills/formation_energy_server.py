#!/usr/bin/env python3
"""FastAPI server for formation-energy inference in crystal_relaxation_rlm.

Primary mode is CHGNet (if installed). Fallback is a deterministic Ewald-based
estimate so the endpoint remains available in lightweight sandboxes.
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel
from pymatgen.core import Structure
import uvicorn

try:
    from pymatgen.core.energy_models import EwaldElectrostaticModel
except ImportError:  # pragma: no cover - compatibility with older pymatgen
    from pymatgen.analysis.energy_models import EwaldElectrostaticModel


class StructureRequest(BaseModel):
    structure_dict: dict[str, Any]


class EnergyResponse(BaseModel):
    energy: float
    method: str


app = FastAPI(title="Crystal Formation Energy Server")
SKILL_VERSION = "formation_energy_server_v3"

_model = None
_model_method = "ewald"


def _skill_log(message: str) -> None:
    print(f"[CRYSTAL_SKILL][server][{SKILL_VERSION}] {message}", flush=True)


def _load_chgnet_model() -> tuple[Any | None, str]:
    """Load CHGNet with optional fine-tuned checkpoint.

    Priority:
    1) CHGNET_PATH env var if it points to a local file
    2) /task/rlm-skills/fine_tuned_chgnet_model.pth if present
    3) Base CHGNet.load() without checkpoint override
    """
    try:
        from chgnet.model import CHGNet  # type: ignore
    except Exception:
        _skill_log("CHGNet import unavailable; using ewald/heuristic fallback")
        return None, "ewald"

    try:
        model = CHGNet.load()
        _skill_log("Loaded base CHGNet model")
    except Exception:
        _skill_log("Failed to load base CHGNet model; using ewald/heuristic fallback")
        return None, "ewald"

    checkpoint = os.environ.get("CHGNET_PATH", "").strip()
    if not checkpoint:
        default_ckpt = "/task/rlm-skills/fine_tuned_chgnet_model.pth"
        if os.path.isfile(default_ckpt):
            checkpoint = default_ckpt

    if checkpoint and os.path.isfile(checkpoint):
        try:
            import torch  # type: ignore

            state_dict = torch.load(checkpoint, map_location="cpu")
            model.load_state_dict(state_dict)
            _skill_log(f"Loaded fine-tuned checkpoint from {checkpoint}")
            return model, "chgnet_finetuned"
        except Exception:
            # Fall back to base model instead of failing startup.
            _skill_log(f"Failed to load checkpoint {checkpoint}; falling back to base CHGNet")
            return model, "chgnet"

    if checkpoint:
        _skill_log(f"Checkpoint path set but file missing: {checkpoint}; using base CHGNet")
    else:
        _skill_log("No checkpoint path provided; using base CHGNet")

    return model, "chgnet"


def _heuristic_energy_per_atom(structure: Structure) -> float:
    """Deterministic fallback when ML/Ewald energies are unavailable."""
    sites = list(structure.sites)
    max_proxy = 0.0
    n = len(sites)
    for i in range(n):
        site_i = sites[i]
        for j in range(i + 1, n):
            site_j = sites[j]
            dist = site_i.distance(site_j)
            if dist <= 1e-8:
                return 10.0
            ri = site_i.specie.atomic_radius or 0.0
            rj = site_j.specie.atomic_radius or 0.0
            expected = max(ri + rj, 0.1)
            compression = max(0.0, (expected - dist) / expected)
            max_proxy = max(max_proxy, 2.0 * compression)
    return float(max_proxy)


@app.on_event("startup")
def _startup() -> None:
    global _model, _model_method
    _model, _model_method = _load_chgnet_model()
    _skill_log(f"Server startup complete: method={_model_method}, model_loaded={_model is not None}")


@app.get("/health")
def health() -> dict[str, Any]:
    payload = {
        "status": "ok",
        "method": _model_method,
        "model_loaded": _model is not None,
    }
    _skill_log(f"Health check requested -> {payload}")
    return payload


@app.post("/predict_structure", response_model=EnergyResponse)
def predict_structure(req: StructureRequest) -> EnergyResponse:
    structure = Structure.from_dict(req.structure_dict)
    _skill_log(f"predict_structure called with n_atoms={len(structure)}")

    if _model is not None:
        pred = _model.predict_structure(structure)
        energy = float(pred.get("e", pred.get("energy")))
        _skill_log(f"Returning CHGNet energy={energy:.6f} (model_method={_model_method})")
        return EnergyResponse(energy=energy, method=_model_method)

    try:
        ewald_total = float(EwaldElectrostaticModel().get_energy(structure))
        energy_per_atom = ewald_total / max(1, len(structure))
        _skill_log(f"Returning Ewald fallback energy={energy_per_atom:.6f}")
        return EnergyResponse(energy=energy_per_atom, method="ewald")
    except Exception:
        # Structures in this benchmark often lack oxidation states; keep service available.
        heuristic_energy = _heuristic_energy_per_atom(structure)
        _skill_log(f"Returning heuristic fallback energy={heuristic_energy:.6f}")
        return EnergyResponse(energy=heuristic_energy, method="heuristic_proxy")


if __name__ == "__main__":
    host = os.environ.get("CRYSTAL_ENERGY_SERVER_HOST", "0.0.0.0")
    port = int(os.environ.get("CRYSTAL_ENERGY_SERVER_PORT", "8000"))
    _skill_log(f"Launching uvicorn host={host} port={port}")
    uvicorn.run("formation_energy_server:app", host=host, port=port)
