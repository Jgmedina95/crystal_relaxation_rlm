# crystal-relaxation-rlm

WIP: this repository is an in-progress migration of the original `crystal_relaxation` environment to an RLM-native implementation.

## Status

- Migration is active and not feature-complete.
- APIs, scoring details, and training configs may change.
- Outputs in this repo should be treated as experimental.

## Goal

Port the legacy crystal relaxation pipeline into a composable RLM environment with:

- sandbox-backed rubric scoring,
- checker-based CIF validation,
- hosted training/eval compatibility, and
- improved observability for skill and rubric execution.

## Quickstart

```bash
prime eval run crystal-relaxation-rlm
```

## Notes

- Environment ID: `crystal-relaxation-rlm`
- This is not yet a stable release.

