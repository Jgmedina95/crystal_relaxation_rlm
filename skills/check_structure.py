#!/usr/bin/env python3
"""
check_structure.py — rubric-style structure checker for crystal relaxation tasks.

The agent calls this after writing a proposed structure to get structured
feedback before committing to a final answer.

Usage:
    python /task/rlm-skills/check_structure.py <path_to_cif>

Reads /task/inputs/task_info.json for target composition and thresholds.
Returns JSON to stdout.

Exit codes:
    0 — structure passes core checks
    1 — structure has issues (feedback included in JSON)
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
import urllib.error
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core import Composition, Structure
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.symmetry.bandstructure import HighSymmKpath

try:
    from pymatgen.core.energy_models import EwaldElectrostaticModel
except ImportError:  # pragma: no cover - compatibility with older pymatgen
    from pymatgen.analysis.energy_models import EwaldElectrostaticModel

try:
    from pymatgen.core.local_env import CrystalNN
except ImportError:  # pragma: no cover - compatibility with older pymatgen
    from pymatgen.analysis.local_env import CrystalNN

try:
    from pymatgen.core.structure_matcher import ElementComparator
except ImportError:  # pragma: no cover - compatibility with older pymatgen
    from pymatgen.analysis.structure_matcher import ElementComparator

TASK_INFO_PATH = Path("/task/inputs/task_info.json")
ENERGY_SERVER_URL = os.environ.get("CRYSTAL_ENERGY_SERVER_URL", "http://127.0.0.1:8000")
SKILL_VERSION = "check_structure_v3"
crystal_nn = CrystalNN()


def _skill_log(message: str) -> None:
    print(f"[CRYSTAL_SKILL][checker][{SKILL_VERSION}] {message}", file=sys.stderr, flush=True)


# ── Utilities mirrored from original rubric style ────────────────────────


def parse_and_validate_cif(cif_text: str, primitive: bool = False) -> tuple[Structure, list[str]]:
    try:
        parser = CifParser.from_str(cif_text)
    except Exception as err:
        raise ValueError(f"Failed to parse CIF: {err}") from err

    structure = parser.parse_structures(primitive=primitive)[0]
    raw_issues: Any = parser.check(structure)
    if raw_issues is None:
        issues: list[str] = []
    elif isinstance(raw_issues, str):
        issues = [raw_issues]
    elif isinstance(raw_issues, Iterable):
        issues = [str(msg) for msg in raw_issues]
    else:
        issues = [str(raw_issues)]
    return structure, issues


def has_same_composition_ratio(structure: Structure, target_composition_str: str) -> bool:
    comparator = ElementComparator()
    target_composition = Composition(target_composition_str)
    return comparator.are_equal(
        structure.composition.reduced_composition,
        target_composition.reduced_composition,
    )


def bond_length_reasonableness_score(structure: Structure, tolerance: float = 0.32, h_factor: float = 2.5) -> float:
    min_ratio = 1 - tolerance
    max_ratio = 1 + tolerance
    score = 0.0
    bond_count = 0

    for i, site in enumerate(structure):
        bonded_sites = crystal_nn.get_nn_info(structure, i)
        if not bonded_sites:
            return -1.0

        for connected in bonded_sites:
            j = connected["site_index"]
            if i == j:
                continue
            other = connected["site"]
            bond_length = site.distance(other)

            is_hydrogen_bond = "H" in [site.specie.symbol, other.specie.symbol]
            electronegativity_diff = abs(site.specie.X - other.specie.X)

            try:
                if electronegativity_diff >= 1.7:
                    if site.specie.X < other.specie.X:
                        expected_length = site.specie.average_cationic_radius + other.specie.average_anionic_radius
                    else:
                        expected_length = site.specie.average_anionic_radius + other.specie.average_cationic_radius
                else:
                    expected_length = site.specie.atomic_radius + other.specie.atomic_radius

                if expected_length is None:
                    continue
            except TypeError:
                continue

            ratio = bond_length / expected_length
            if is_hydrogen_bond:
                if ratio < h_factor:
                    score += 1.0
            else:
                if min_ratio < ratio < max_ratio:
                    score += 1.0
            bond_count += 1

    if bond_count == 0:
        return 0.0
    return score / bond_count


def _force_proxy(structure: Structure) -> tuple[float, bool]:
    """Estimate force quality from close-contact compression severity.

    Returns:
        (max_force_proxy, forces_reasonable)
    """
    max_proxy = 0.0
    sites = list(structure.sites)
    n = len(sites)
    for i in range(n):
        site_i = sites[i]
        for j in range(i + 1, n):
            site_j = sites[j]
            dist = site_i.distance(site_j)
            if dist <= 1e-8:
                max_proxy = max(max_proxy, 10.0)
                continue
            ri = site_i.specie.atomic_radius or 0.0
            rj = site_j.specie.atomic_radius or 0.0
            expected = max(ri + rj, 0.1)
            compression = max(0.0, (expected - dist) / expected)
            proxy = 2.0 * compression
            max_proxy = max(max_proxy, proxy)

    return max_proxy, max_proxy < 0.1


def _estimate_formation_energy_per_atom(structure: Structure, bond_score: float, max_force_proxy: float) -> tuple[float, str]:
    """Estimate formation energy in eV/atom.

    Primary method uses pymatgen EwaldElectrostaticModel when possible.
    Fallback is a deterministic heuristic proxy derived from bond/force quality.
    """
    # Prefer the FastAPI formation-energy server when available.
    try:
        _skill_log(f"Requesting server energy from {ENERGY_SERVER_URL}/predict_structure")
        payload = json.dumps({"structure_dict": structure.as_dict()}).encode("utf-8")
        req = urllib.request.Request(
            f"{ENERGY_SERVER_URL}/predict_structure",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and "energy" in data:
            method = str(data.get("method", "server"))
            _skill_log(f"Server energy success: method={method} energy={float(data['energy']):.6f}")
            return float(data["energy"]), f"server:{method}"
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        _skill_log(f"Server energy failed: {type(exc).__name__}: {exc}")

    # Local fallback (still deterministic) when server is unavailable.
    try:
        ewald_model = EwaldElectrostaticModel()
        ewald_total = float(ewald_model.get_energy(structure))
        _skill_log("Using local ewald fallback")
        return ewald_total / max(1, len(structure)), "ewald"
    except Exception as exc:
        _skill_log(f"Local ewald fallback failed: {type(exc).__name__}: {exc}")

    # Fallback proxy: lower is better, on an energy-like scale.
    clipped_bond = max(0.0, min(1.0, bond_score if bond_score >= 0 else 0.0))
    proxy = (1.0 - clipped_bond) + max_force_proxy
    _skill_log(f"Using heuristic_proxy fallback energy={proxy:.6f}")
    return proxy, "heuristic_proxy"


def _spacegroup_metrics(structure: Structure, target_spacegroup: int | None) -> tuple[int | None, bool | None]:
    try:
        spg = int(SpacegroupAnalyzer(structure).get_space_group_number())
    except Exception:
        spg = None

    if target_spacegroup is None or spg is None:
        return spg, None
    return spg, spg == int(target_spacegroup)


def _kpath_ok(structure: Structure) -> bool:
    """Simple pymatgen sanity signal: can a high-symmetry k-path be built?"""
    try:
        _ = HighSymmKpath(structure)
        return True
    except Exception:
        return False


# ── Main validation ──────────────────────────────────────────────────────


def check_structure(cif_path: Path, task_info: dict[str, Any]) -> dict[str, Any]:
    _skill_log(f"check_structure called: cif_path={cif_path}")
    issues: list[str] = []
    warnings: list[str] = []

    if not cif_path.exists():
        return {
            "valid": False,
            "issues": [f"File not found: {cif_path}"],
            "warnings": [],
            "reward_breakdown": {},
            "feedback": f"File not found: {cif_path}. Make sure you write the structure before checking.",
        }

    text = cif_path.read_text(errors="replace").strip()
    if not text:
        return {
            "valid": False,
            "issues": ["File is empty."],
            "warnings": [],
            "reward_breakdown": {},
            "feedback": "The CIF file is empty. Write a valid CIF structure first.",
        }

    breakdown: dict[str, Any] = {
        "composition_match": False,
        "spacegroup_match": None,
        "spacegroup_number": None,
        "formation_energy_below_threshold": False,
        "formation_energy_value": None,
        "formation_energy_method": None,
        "forces_reasonable": False,
        "max_force_proxy": None,
        "bond_score": None,
        "bond_lengths_reasonable": False,
        "kpath_constructable": False,
    }

    try:
        structure, validation_messages = parse_and_validate_cif(text, primitive=False)
    except Exception as err:
        return {
            "valid": False,
            "issues": [str(err)],
            "warnings": [],
            "reward_breakdown": breakdown,
            "feedback": f"CIF parsing failed: {err}",
        }

    if validation_messages:
        warnings.extend(str(msg) for msg in validation_messages)

    n_atoms = len(structure)
    target_formula: str | None = task_info.get("target_composition")
    target_spacegroup = task_info.get("target_spacegroup")
    threshold = float(task_info.get("formation_energy_threshold", 0.1))

    if n_atoms == 0:
        issues.append("No atoms parsed from CIF.")

    if target_formula:
        try:
            composition_match = has_same_composition_ratio(structure, target_formula)
            breakdown["composition_match"] = composition_match
            if not composition_match:
                issues.append(
                    f"Composition mismatch: found {structure.composition.reduced_formula}, expected {target_formula}."
                )
        except Exception as err:
            warnings.append(f"Composition check failed: {err}")
    else:
        warnings.append("No target composition specified; composition check skipped.")

    spacegroup_number, spacegroup_match = _spacegroup_metrics(structure, target_spacegroup)
    breakdown["spacegroup_number"] = spacegroup_number
    breakdown["spacegroup_match"] = spacegroup_match
    if target_spacegroup is not None and spacegroup_match is False:
        issues.append(
            f"Spacegroup mismatch: found {spacegroup_number}, expected {target_spacegroup}."
        )

    bond_score = bond_length_reasonableness_score(structure)
    breakdown["bond_score"] = bond_score
    breakdown["bond_lengths_reasonable"] = bond_score >= 0.75
    if bond_score < 0:
        issues.append("Bond check failed: isolated atoms detected (no local bonds).")
    elif bond_score < 0.75:
        issues.append(f"Bond lengths look unreasonable (bond_score={bond_score:.3f}, target >= 0.75).")

    max_force_proxy, forces_reasonable = _force_proxy(structure)
    breakdown["max_force_proxy"] = max_force_proxy
    breakdown["forces_reasonable"] = forces_reasonable
    if not forces_reasonable:
        issues.append(
            f"Force proxy indicates possible atomic clashes (max_force_proxy={max_force_proxy:.3f}, target < 0.1)."
        )

    formation_energy_value, formation_energy_method = _estimate_formation_energy_per_atom(
        structure, bond_score, max_force_proxy
    )
    _skill_log(
        "Computed metrics: "
        f"composition_match={breakdown['composition_match']} "
        f"spacegroup_match={breakdown['spacegroup_match']} "
        f"formation_energy_method={formation_energy_method} "
        f"formation_energy={formation_energy_value:.6f} "
        f"forces_reasonable={forces_reasonable} "
        f"bond_score={bond_score:.6f}"
    )
    breakdown["formation_energy_value"] = float(formation_energy_value)
    breakdown["formation_energy_method"] = formation_energy_method
    breakdown["formation_energy_below_threshold"] = float(formation_energy_value) <= threshold
    if not breakdown["formation_energy_below_threshold"]:
        issues.append(
            "Estimated formation energy is above threshold: "
            f"{formation_energy_value:.4f} eV/atom > {threshold:.4f} eV/atom "
            f"(method={formation_energy_method})."
        )

    breakdown["kpath_constructable"] = _kpath_ok(structure)
    if not breakdown["kpath_constructable"]:
        warnings.append("HighSymmKpath could not be constructed; symmetry may be unstable.")

    valid = len(issues) == 0

    feedback_lines = [
        f"atoms={n_atoms}",
        f"composition={structure.composition.reduced_formula}",
        f"spacegroup={breakdown['spacegroup_number']}",
        (
            f"formation_energy={breakdown['formation_energy_value']:.4f} eV/atom "
            f"(threshold={threshold:.4f}, method={formation_energy_method})"
        ),
        f"forces_reasonable={breakdown['forces_reasonable']} (max_force_proxy={max_force_proxy:.3f})",
        f"bond_score={bond_score:.3f} (reasonable={breakdown['bond_lengths_reasonable']})",
    ]

    if valid:
        feedback = "PASS: structure is good based on current rubric checks.\n" + "\n".join(feedback_lines)
    else:
        numbered = "\n".join(f"  {i}. {issue}" for i, issue in enumerate(issues, 1))
        feedback = (
            "FAIL: structure is not good yet based on current rubric checks.\n"
            + "\n".join(feedback_lines)
            + "\nIssues:\n"
            + numbered
            + "\nFix and re-run check_structure."
        )

    return {
        "valid": valid,
        "issues": issues,
        "warnings": warnings,
        "n_atoms": n_atoms,
        "composition": structure.composition.reduced_formula,
        "reward_breakdown": breakdown,
        "feedback": feedback,
    }


# ── CLI ──────────────────────────────────────────────────────────────────


def main() -> None:
    _skill_log("CLI entrypoint started")
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: check_structure.py <path_to_cif>"}))
        sys.exit(1)

    cif_path = Path(sys.argv[1])

    task_info: dict = {}
    if TASK_INFO_PATH.exists():
        try:
            task_info = json.loads(TASK_INFO_PATH.read_text())
        except Exception:
            pass

    result = check_structure(cif_path, task_info)
    _skill_log(f"check_structure completed: valid={result.get('valid')} issues={len(result.get('issues', []))}")
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
