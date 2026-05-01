from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

# Python 3.14 compatibility: verifiers currently imports Traversable from
# importlib.abc, where it was removed. Re-export it from importlib.resources.abc.
import importlib.abc as _importlib_abc
from importlib.resources.abc import Traversable as _ResourcesTraversable

if not hasattr(_importlib_abc, "Traversable"):
    _importlib_abc.Traversable = _ResourcesTraversable  # type: ignore[attr-defined]

import verifiers as vf
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from pymatgen.core import Composition, Structure
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from verifiers.envs.experimental.composable import SandboxSpec, SandboxTaskSet
from verifiers.types import State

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

DEFAULT_DATASET = "4everStudent/crystal-relaxation-mp20-with-clusters"
RUBRIC_VERSION = "taskset_rubric_v2"
DEFAULT_ENABLED_RUBRICS = [
    "format",
    "composition",
    "spacegroup_classification",
    "formation_energy",
    "forces",
    "bond_lengths",
]
DEFAULT_RUBRIC_WEIGHTS = {
    "format": 0.10,
    "composition": 0.15,
    "spacegroup_classification": 0.15,
    "formation_energy": 0.60,
    "forces": 0.24,
    "bond_lengths": 0.15,
}
crystal_nn = CrystalNN()


def _rubric_log(message: str) -> None:
    logging.getLogger("crystal_relaxation_rlm.rubric").warning(
        "[CRYSTAL_RUBRIC][%s] %s", RUBRIC_VERSION, message
    )


def _extract_submission_text(completion: Any = None, state: Any = None) -> str:
    final_answer = ""
    if isinstance(state, dict):
        final_answer = str(state.get("final_answer", "") or "")
    completion_text = "" if completion is None else str(completion)
    return final_answer.strip() or completion_text.strip()


def _parse_and_validate_cif(cif_text: str) -> tuple[Structure, bool]:
    parser = CifParser.from_str(cif_text)
    structure = parser.parse_structures(primitive=False)[0]
    return structure, True


def _has_same_composition_ratio(structure: Structure, target_composition_str: str) -> bool:
    comparator = ElementComparator()
    target_composition = Composition(target_composition_str)
    return comparator.are_equal(
        structure.composition.reduced_composition,
        target_composition.reduced_composition,
    )


def _bond_length_reasonableness_score(structure: Structure, tolerance: float = 0.32, h_factor: float = 2.5) -> float:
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
            max_proxy = max(max_proxy, 2.0 * compression)

    return max_proxy, max_proxy < 0.1


def _estimate_formation_energy_per_atom(structure: Structure, bond_score: float, max_force_proxy: float) -> float:
    try:
        ewald_total = float(EwaldElectrostaticModel().get_energy(structure))
        return ewald_total / max(1, len(structure))
    except Exception:
        clipped_bond = max(0.0, min(1.0, bond_score if bond_score >= 0 else 0.0))
        return (1.0 - clipped_bond) + max_force_proxy


def _compute_rubric_metrics(completion: Any, state: Any) -> dict[str, Any]:
    text = _extract_submission_text(completion=completion, state=state)
    info = state.get("info", {}) if isinstance(state, dict) else {}

    metrics: dict[str, Any] = {
        "format": 0.0,
        "composition": 0.0,
        "spacegroup_classification": 0.0,
        "formation_energy": 0.0,
        "forces": 0.0,
        "bond_lengths": 0.0,
        "formation_energy_value": None,
        "max_force_proxy": None,
        "bond_score": None,
    }

    if not text:
        return metrics

    lowered = text.lower()
    has_data_block = "data_" in lowered
    has_cell = "_cell_length_a" in lowered and "_cell_length_b" in lowered and "_cell_length_c" in lowered
    has_atoms = "_atom_site_" in lowered
    format_ok = has_data_block and has_cell and has_atoms
    metrics["format"] = 1.0 if format_ok else 0.0
    if not format_ok:
        return metrics

    try:
        structure, _ = _parse_and_validate_cif(text)
    except Exception:
        return metrics

    target_formula = info.get("target_composition")
    if target_formula:
        try:
            metrics["composition"] = 1.0 if _has_same_composition_ratio(structure, str(target_formula)) else 0.0
        except Exception:
            metrics["composition"] = 0.0

    target_spacegroup = info.get("target_spacegroup")
    if target_spacegroup is None:
        metrics["spacegroup_classification"] = 1.0
    else:
        try:
            found = int(SpacegroupAnalyzer(structure).get_space_group_number())
            metrics["spacegroup_classification"] = 1.0 if found == int(target_spacegroup) else 0.0
        except Exception:
            metrics["spacegroup_classification"] = 0.0

    bond_score = _bond_length_reasonableness_score(structure)
    metrics["bond_score"] = bond_score
    metrics["bond_lengths"] = 1.0 if bond_score >= 0.75 else 0.0

    max_force_proxy, forces_reasonable = _force_proxy(structure)
    metrics["max_force_proxy"] = max_force_proxy
    metrics["forces"] = 1.0 if forces_reasonable else 0.0

    threshold = float(info.get("formation_energy_threshold", 0.1))
    formation_energy = _estimate_formation_energy_per_atom(structure, bond_score, max_force_proxy)
    metrics["formation_energy_value"] = formation_energy
    metrics["formation_energy"] = 1.0 if float(formation_energy) <= threshold else 0.0
    return metrics


def _metrics_for_state(completion: Any, state: Any) -> dict[str, Any]:
    completion_text = _extract_submission_text(completion=completion, state=state)
    if isinstance(state, dict):
        cache = state.get("rubric_metrics")
        cached_completion = state.get("rubric_metrics_completion")
        if isinstance(cache, dict) and cached_completion == completion_text:
            _rubric_log("Using cached rubric metrics for current completion")
            return cache

    metrics = _compute_rubric_metrics(completion=completion, state=state)
    _rubric_log(
        "Computed metrics "
        f"format={metrics.get('format')} "
        f"composition={metrics.get('composition')} "
        f"spacegroup={metrics.get('spacegroup_classification')} "
        f"formation_energy={metrics.get('formation_energy')} "
        f"forces={metrics.get('forces')} "
        f"bond_lengths={metrics.get('bond_lengths')} "
        f"formation_energy_value={metrics.get('formation_energy_value')}"
    )
    if isinstance(state, dict):
        state["rubric_metrics"] = metrics
        state["rubric_metrics_completion"] = completion_text
        info = state.get("info")
        if isinstance(info, dict):
            info["reward_breakdown"] = {
                "format_valid": bool(metrics.get("format", 0.0) > 0.0),
                "composition_match": bool(metrics.get("composition", 0.0) > 0.0),
                "spacegroup_match": bool(metrics.get("spacegroup_classification", 0.0) > 0.0),
                "formation_energy_below_threshold": bool(metrics.get("formation_energy", 0.0) > 0.0),
                "forces_reasonable": bool(metrics.get("forces", 0.0) > 0.0),
                "bond_lengths_reasonable": bool(metrics.get("bond_lengths", 0.0) > 0.0),
                "formation_energy_value": metrics.get("formation_energy_value"),
                "max_force_proxy": metrics.get("max_force_proxy"),
                "bond_score": metrics.get("bond_score"),
            }
    return metrics


class CrystalSandboxRubric(vf.Rubric):
    def __init__(
        self,
        taskset: "CrystalRelaxationTaskSet",
        enabled_rubrics: list[str],
        rubric_weights: dict[str, float],
    ):
        self.taskset = taskset
        self.enabled_rubrics = list(enabled_rubrics)
        self.rubric_weights = dict(rubric_weights)

        reward_func_map: dict[str, Any] = {
            "format": self.format_reward,
            "composition": self.composition_reward,
            "spacegroup_classification": self.spacegroup_reward,
            "formation_energy": self.formation_energy_reward,
            "forces": self.forces_reward,
            "bond_lengths": self.bond_lengths_reward,
        }

        funcs: list[Any] = []
        weights: list[float] = []
        for name in self.enabled_rubrics:
            if name in reward_func_map:
                funcs.append(reward_func_map[name])
                weights.append(float(self.rubric_weights.get(name, 1.0)))

        if not funcs:
            funcs = [self.format_reward]
            weights = [1.0]

        super().__init__(funcs=funcs, weights=weights)

    async def _score_with_checker(self, completion: Any, state: Any) -> dict[str, Any]:
        completion_text = _extract_submission_text(completion=completion, state=state)
        if isinstance(state, dict):
            cache = state.get("rubric_metrics")
            cached_completion = state.get("rubric_metrics_completion")
            if isinstance(cache, dict) and cached_completion == completion_text:
                _rubric_log("Using cached rubric metrics for current completion")
                return cache

        if not isinstance(state, dict):
            return _compute_rubric_metrics(completion=completion, state=state)

        sandbox_client = state.get("sandbox_client")
        sandbox_id = state.get("sandbox_id")
        if not sandbox_client or not sandbox_id:
            _rubric_log("Sandbox handle unavailable during scoring; using local fallback")
            metrics = _compute_rubric_metrics(completion=completion, state=state)
            state["rubric_metrics"] = metrics
            state["rubric_metrics_completion"] = completion_text
            return metrics

        metrics: dict[str, Any] = {
            "format": 0.0,
            "composition": 0.0,
            "spacegroup_classification": 0.0,
            "formation_energy": 0.0,
            "forces": 0.0,
            "bond_lengths": 0.0,
            "formation_energy_value": None,
            "formation_energy_method": None,
            "max_force_proxy": None,
            "bond_score": None,
        }

        if not completion_text:
            try:
                read_final_cmd = "python - <<'PY'\nfrom pathlib import Path\nprint(Path('/task/final.cif').read_text(encoding='utf-8', errors='replace'))\nPY"
                read_final = await sandbox_client.execute_command(sandbox_id, read_final_cmd, timeout=20)
                completion_text = str(read_final.stdout or "").strip()
                if completion_text:
                    _rubric_log("Completion text empty; using /task/final.cif contents from sandbox")
            except Exception:
                completion_text = ""

        if not completion_text:
            state["rubric_metrics"] = metrics
            state["rubric_metrics_completion"] = completion_text
            return metrics

        # Keep format scoring local and deterministic from the completion text.
        lowered = completion_text.lower()
        has_data_block = "data_" in lowered
        has_cell = "_cell_length_a" in lowered and "_cell_length_b" in lowered and "_cell_length_c" in lowered
        has_atoms = "_atom_site_" in lowered
        metrics["format"] = 1.0 if (has_data_block and has_cell and has_atoms) else 0.0

        payload_b64 = base64.b64encode(completion_text.encode("utf-8")).decode("ascii")
        write_cmd = (
            "python - <<'PY'\n"
            "import base64\n"
            "from pathlib import Path\n"
            f"payload = {payload_b64!r}\n"
            "cif_text = base64.b64decode(payload).decode('utf-8', errors='replace')\n"
            "Path('/task/final.cif').write_text(cif_text, encoding='utf-8')\n"
            "Path('/task/proposed_structure.cif').write_text(cif_text, encoding='utf-8')\n"
            "print('wrote:/task/final.cif')\n"
            "PY"
        )
        await sandbox_client.execute_command(sandbox_id, write_cmd, timeout=30)

        run_checker_cmd = (
            "python - <<'PY'\n"
            "import json\n"
            "import subprocess\n"
            "from pathlib import Path\n"
            "py = 'python3'\n"
            "kernel_path = Path('/tmp/rlm-kernel-python')\n"
            "if kernel_path.exists():\n"
            "    candidate = kernel_path.read_text(encoding='utf-8').strip()\n"
            "    if candidate:\n"
            "        py = candidate\n"
            "result = subprocess.run([py, '/task/rlm-skills/check_structure.py', '/task/final.cif'], capture_output=True, text=True)\n"
            "print(json.dumps({'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}))\n"
            "PY"
        )

        last_error = ""
        checker_payload: dict[str, Any] | None = None
        for attempt in (1, 2):
            try:
                checker_result = await sandbox_client.execute_command(sandbox_id, run_checker_cmd, timeout=120)
                checker_payload = json.loads((checker_result.stdout or "").strip() or "{}")
                break
            except Exception as exc:  # pragma: no cover - transient sandbox failures
                last_error = f"attempt={attempt} {type(exc).__name__}: {exc}"
                _rubric_log(f"Checker execution transient failure: {last_error}")

        if checker_payload is None:
            _rubric_log(f"Falling back to local metric computation: {last_error}")
            fallback = _compute_rubric_metrics(completion=completion, state=state)
            state["rubric_metrics"] = fallback
            state["rubric_metrics_completion"] = completion_text
            return fallback

        checker_stdout = str(checker_payload.get("stdout") or "").strip()
        checker_stderr = str(checker_payload.get("stderr") or "").strip()
        checker_json: dict[str, Any] = {}
        try:
            checker_json = json.loads(checker_stdout) if checker_stdout else {}
        except json.JSONDecodeError:
            _rubric_log("Checker output was not valid JSON; using local fallback")
            fallback = _compute_rubric_metrics(completion=completion, state=state)
            state["rubric_metrics"] = fallback
            state["rubric_metrics_completion"] = completion_text
            return fallback

        breakdown = checker_json.get("reward_breakdown", {})
        if isinstance(breakdown, dict):
            metrics["composition"] = 1.0 if breakdown.get("composition_match") else 0.0
            metrics["spacegroup_classification"] = 1.0 if breakdown.get("spacegroup_match") else 0.0
            metrics["formation_energy"] = 1.0 if breakdown.get("formation_energy_below_threshold") else 0.0
            metrics["forces"] = 1.0 if breakdown.get("forces_reasonable") else 0.0
            metrics["bond_lengths"] = 1.0 if breakdown.get("bond_lengths_reasonable") else 0.0
            metrics["formation_energy_value"] = breakdown.get("formation_energy_value")
            metrics["formation_energy_method"] = breakdown.get("formation_energy_method")
            metrics["max_force_proxy"] = breakdown.get("max_force_proxy")
            metrics["bond_score"] = breakdown.get("bond_score")

        if isinstance(state.get("info"), dict):
            state["info"]["reward_breakdown"] = breakdown
            state["info"]["checker_feedback"] = checker_json.get("feedback")
            state["info"]["checker_stderr"] = checker_stderr
            state["info"]["checker_exit_code"] = checker_payload.get("exit_code")

        _rubric_log(
            "Computed metrics "
            f"format={metrics.get('format')} "
            f"composition={metrics.get('composition')} "
            f"spacegroup={metrics.get('spacegroup_classification')} "
            f"formation_energy={metrics.get('formation_energy')} "
            f"forces={metrics.get('forces')} "
            f"bond_lengths={metrics.get('bond_lengths')} "
            f"formation_energy_value={metrics.get('formation_energy_value')} "
            f"method={metrics.get('formation_energy_method')}"
        )

        state["rubric_metrics"] = metrics
        state["rubric_metrics_completion"] = completion_text
        return metrics

    async def format_reward(self, completion: Any = None, state: Any = None, **_: Any) -> float:
        value = float((await self._score_with_checker(completion, state)).get("format", 0.0))
        _rubric_log(f"format_reward -> {value}")
        return value

    async def composition_reward(self, completion: Any = None, state: Any = None, **_: Any) -> float:
        value = float((await self._score_with_checker(completion, state)).get("composition", 0.0))
        _rubric_log(f"composition_reward -> {value}")
        return value

    async def spacegroup_reward(self, completion: Any = None, state: Any = None, **_: Any) -> float:
        value = float((await self._score_with_checker(completion, state)).get("spacegroup_classification", 0.0))
        _rubric_log(f"spacegroup_reward -> {value}")
        return value

    async def formation_energy_reward(self, completion: Any = None, state: Any = None, **_: Any) -> float:
        value = float((await self._score_with_checker(completion, state)).get("formation_energy", 0.0))
        _rubric_log(f"formation_energy_reward -> {value}")
        return value

    async def forces_reward(self, completion: Any = None, state: Any = None, **_: Any) -> float:
        value = float((await self._score_with_checker(completion, state)).get("forces", 0.0))
        _rubric_log(f"forces_reward -> {value}")
        return value

    async def bond_lengths_reward(self, completion: Any = None, state: Any = None, **_: Any) -> float:
        value = float((await self._score_with_checker(completion, state)).get("bond_lengths", 0.0))
        _rubric_log(f"bond_lengths_reward -> {value}")
        return value

    @vf.cleanup
    async def cleanup_sandbox(self, state: State) -> None:
        sandbox_client = state.get("sandbox_client") if isinstance(state, dict) else None
        sandbox_id = state.get("sandbox_id") if isinstance(state, dict) else None
        if not sandbox_client or not sandbox_id:
            return
        try:
            await sandbox_client.delete(sandbox_id)
            _rubric_log(f"cleanup_sandbox deleted sandbox_id={sandbox_id}")
        except Exception as exc:  # pragma: no cover - defensive cleanup
            _rubric_log(f"cleanup_sandbox failed for sandbox_id={sandbox_id}: {type(exc).__name__}: {exc}")


def _load_dataset_flexible(dataset_path: str, split: str = "train") -> Dataset:
    """Load a dataset from HF hub, local file, or load_from_disk directory."""
    path_obj = Path(dataset_path)

    if path_obj.exists():
        if path_obj.is_dir():
            ds = load_from_disk(str(path_obj))
        else:
            suffix = path_obj.suffix.lower()
            if suffix == ".json":
                ds = Dataset.from_json(str(path_obj))
            elif suffix == ".csv":
                ds = Dataset.from_csv(str(path_obj))
            else:
                raise ValueError(f"Unsupported local dataset file extension: {suffix}")
    else:
        ds = load_dataset(dataset_path)

    if isinstance(ds, DatasetDict):
        if split in ds:
            return ds[split]
        first_split = next(iter(ds.keys()))
        return ds[first_split]
    return ds


def _extract_first_present(row: dict[str, Any], candidates: list[str]) -> Any:
    for key in candidates:
        value = row.get(key)
        if value is not None:
            return value
    return None


def _build_question(info: dict[str, Any]) -> str:
    threshold = info.get("formation_energy_threshold")
    constraints = []
    if threshold is not None:
        constraints.append(f"formation energy threshold: {threshold} eV/atom")

    constraints_line = "No additional constraints."
    if constraints:
        constraints_line = "Constraints: " + "; ".join(constraints) + "."

    return (
        "Relax the provided crystal structure and produce a final CIF. "
        "You must do this manually by editing/rebuilding CIF content from the original file, "
        "not by delegating to an external relaxation service.\n\n"
        f"{constraints_line}\n"
        "Infer composition and spacegroup directly from the input CIF; do not assume hidden labels.\n"
        "Input file: /task/inputs/unrelaxed.cif\n"
        "Write candidate output to: /task/proposed_structure.cif\n"
        "Run checker from the active kernel interpreter (do NOT use !python):\n"
        "  import sys, subprocess\n"
        "  subprocess.run([sys.executable, '/task/rlm-skills/check_structure.py', '/task/proposed_structure.cif'], check=False)\n"
        "Once checks are good, copy to: /task/final.cif\n"
        "Final response must be ONLY the raw final CIF text (start with data_, include _atom_site_ block, no commentary)."
    )


class CrystalRelaxationTaskSet(SandboxTaskSet):
    """Composable TaskSet for crystal relaxation tasks."""

    default_workdir = "/task"

    def __init__(
        self,
        dataset: Dataset,
        name: str = "crystal-relaxation",
        sandbox_image: str = "python:3.11-slim",
        cpu_cores: int = 4,
        memory_gb: int = 8,
        disk_size_gb: int = 10,
        timeout_minutes: int = 60,
        enabled_rubrics: list[str] | None = None,
        rubric_weights: dict[str, float] | None = None,
    ):
        super().__init__(dataset=dataset, name=name)
        self.sandbox_image = sandbox_image
        self.cpu_cores = cpu_cores
        self.memory_gb = memory_gb
        self.disk_size_gb = disk_size_gb
        self.timeout_minutes = timeout_minutes
        self.enabled_rubrics = list(enabled_rubrics or DEFAULT_ENABLED_RUBRICS)
        self.rubric_weights = dict(DEFAULT_RUBRIC_WEIGHTS)
        if rubric_weights:
            self.rubric_weights.update(rubric_weights)

    def get_instruction(self, info: dict) -> str:
        return info.get("question") or _build_question(info)

    def get_sandbox_spec(self, info: dict) -> SandboxSpec:
        return SandboxSpec(
            image=info.get("sandbox_image", self.sandbox_image),
            cpu_cores=int(info.get("cpu_cores", self.cpu_cores)),
            memory_gb=int(info.get("memory_gb", self.memory_gb)),
            disk_size_gb=int(info.get("disk_size_gb", self.disk_size_gb)),
            timeout_minutes=int(info.get("timeout_minutes", self.timeout_minutes)),
        )

    def get_workdir(self, info: dict) -> str:
        return str(info.get("workdir", self.default_workdir))

    def get_rubric(self) -> vf.Rubric:
        _rubric_log(f"Building rubric with enabled={self.enabled_rubrics} weights={self.rubric_weights}")
        return CrystalSandboxRubric(
            taskset=self,
            enabled_rubrics=self.enabled_rubrics,
            rubric_weights=self.rubric_weights,
        )

    async def setup(self, state: State) -> None:
        """Populate the sandbox inputs/ directory before the agent starts.

        Writes:
          <workdir>/inputs/unrelaxed.cif  — the initial crystal structure
          <workdir>/inputs/task_info.json — target composition, thresholds, etc.
        """
        info = state.get("info") or {}
        initial_structure = info.get("initial_structure")
        if not isinstance(initial_structure, str) or not initial_structure.strip():
            return

        sandbox_id = state.get("sandbox_id")
        sandbox_client = state.get("sandbox_client")
        if not sandbox_id or sandbox_client is None:
            return

        workdir = self.get_workdir(info)

        # Build task_info payload (everything the check tool needs)
        task_info = {
            "instance_id": info.get("instance_id"),
            "target_composition": info.get("target_composition"),
            "target_spacegroup": info.get("target_spacegroup"),
            "formation_energy_threshold": info.get("formation_energy_threshold"),
            "initial_energy": info.get("initial_energy"),
        }

        cif_encoded = base64.b64encode(initial_structure.encode("utf-8")).decode("ascii")
        task_info_json = __import__("json").dumps(task_info)

        cmd = (
            "python - <<'PY'\n"
            "import base64, json\n"
            "from pathlib import Path\n"
            f"inputs_dir = Path({workdir!r}) / 'inputs'\n"
            "inputs_dir.mkdir(parents=True, exist_ok=True)\n"
            f"cif_payload = {cif_encoded!r}\n"
            "(inputs_dir / 'unrelaxed.cif').write_text(base64.b64decode(cif_payload).decode('utf-8'))\n"
            f"task_info = {task_info_json!r}\n"
            "(inputs_dir / 'task_info.json').write_text(task_info)\n"
            "print('inputs_dir:', inputs_dir)\n"
            "PY"
        )
        await sandbox_client.execute_command(sandbox_id, cmd, timeout=30)


def make_crystal_taskset(
    dataset_path: str = DEFAULT_DATASET,
    split: str = "train",
    max_examples: int | None = None,
    name: str = "crystal-relaxation",
    sandbox_image: str = "python:3.11-slim",
    cpu_cores: int = 4,
    memory_gb: int = 8,
    disk_size_gb: int = 10,
    timeout_minutes: int = 60,
    enabled_rubrics: list[str] | None = None,
    rubric_weights: dict[str, float] | None = None,
) -> CrystalRelaxationTaskSet:
    """Build CrystalRelaxationTaskSet from HF/local dataset.

    Returned dataset rows follow the TaskSet row shape:
    - question: str
    - info: dict
    - answer: str
    """
    ds = _load_dataset_flexible(dataset_path, split=split)

    def transform(row: dict[str, Any], idx: int) -> dict[str, Any]:
        initial_structure = _extract_first_present(
            row,
            ["initial_structure", "structure", "cif_unrelaxed", "cif_file", "cif", "input_cif", "input_structure"],
        )
        if not isinstance(initial_structure, str) or not initial_structure.strip():
            raise ValueError(
                "Could not find a non-empty initial structure in row. "
                "Expected one of: initial_structure, structure, cif, input_cif, input_structure."
            )

        target_composition = _extract_first_present(
            row, ["target_composition", "composition", "pretty_formula", "target_formula"]
        )
        threshold = _extract_first_present(
            row,
            [
                "formation_energy_threshold",
                "energy_threshold",
                "target_energy_threshold",
            ],
        )
        threshold = 0.1 if threshold is None else threshold

        instance_id = _extract_first_present(row, ["instance_id", "example_id", "material_id", "id"])
        if instance_id is None:
            instance_id = f"crystal_{idx:06d}"

        e_initial = _extract_first_present(row, ["E_initial", "initial_energy", "e_initial"])
        target_spacegroup = _extract_first_present(
            row, ["target_spacegroup", "space_group_number", "spacegroup_number"]
        )
        info = {
            "instance_id": str(instance_id),
            "repo": "crystal_relaxation",
            "initial_structure": initial_structure,
            "target_composition": target_composition,
            "target_spacegroup": int(target_spacegroup) if target_spacegroup is not None else None,
            "formation_energy_threshold": threshold,
            "initial_energy": float(e_initial) if e_initial is not None else None,
            "source": dataset_path,
        }

        question = str(row.get("question") or "").strip() or _build_question(info)
        answer = str(row.get("answer") or row.get("solution") or row.get("cif_file") or "")

        return {
            "question": question,
            "info": info,
            "answer": answer,
        }

    ds = ds.map(transform, with_indices=True, remove_columns=ds.column_names)
    if max_examples is not None:
        ds = ds.select(range(min(max_examples, len(ds))))

    return CrystalRelaxationTaskSet(
        dataset=ds,
        name=name,
        sandbox_image=sandbox_image,
        cpu_cores=cpu_cores,
        memory_gb=memory_gb,
        disk_size_gb=disk_size_gb,
        timeout_minutes=timeout_minutes,
        enabled_rubrics=enabled_rubrics,
        rubric_weights=rubric_weights,
    )
