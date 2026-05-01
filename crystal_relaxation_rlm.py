import verifiers as vf

# Python 3.14 compatibility: verifiers currently imports Traversable from
# importlib.abc, where it was removed. Re-export it from importlib.resources.abc.
import importlib.abc as _importlib_abc
from importlib.resources.abc import Traversable as _ResourcesTraversable

if not hasattr(_importlib_abc, "Traversable"):
    _importlib_abc.Traversable = _ResourcesTraversable  # type: ignore[attr-defined]

from harness import crystal_relaxation_harness
from taskset import make_crystal_taskset


def load_environment(
    dataset_path: str = "4everStudent/crystal-relaxation-mp20-with-clusters",
    max_examples: int | None = None,
    max_turns: int = 10,
    enabled_rubrics: list[str] | None = None,
    rubric_weights: dict[str, float] | None = None,
    **kwargs,
) -> vf.Environment:
    """Load the crystal relaxation ComposableEnv."""
    import numpy as np  # noqa: F401

    from verifiers.envs.experimental.composable import ComposableEnv

    taskset = make_crystal_taskset(
        dataset_path=dataset_path,
        max_examples=max_examples,
        enabled_rubrics=enabled_rubrics,
        rubric_weights=rubric_weights,
    )
    harness = crystal_relaxation_harness(max_turns=max_turns)
    return ComposableEnv(taskset=taskset, harness=harness, keep_sandbox_for_scoring=True, **kwargs)
