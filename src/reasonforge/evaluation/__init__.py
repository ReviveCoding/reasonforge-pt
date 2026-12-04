"""Protected evaluation evidence contracts."""

from .overoptimization import E17Protocol, analyze_e17, preflight_e17
from .protected_outputs import (
    DeterministicGraderResult,
    ProtectedOutputIdentity,
    ProtectedOutputIntegrityError,
    ProtectedOutputRecord,
    ProtectedOutputVerification,
    ProtectedOutputWriter,
    publish_deterministic_rescore,
    verify_deterministic_rescore,
)

# Benchmark adapters depend on optional dataset readers. Import them only
# when a caller requests a generation or scoring API.
_PROTOCOL_EXPORTS = {
    "FrozenProtectedRunPlan",
    "ProtectedBenchmarkSpec",
    "ProtectedGenerationConfig",
    "ProtectedGenerationExample",
    "freeze_run_plan",
    "load_benchmark_specs",
    "load_run_plan",
    "run_protected_predictions",
    "score_protected_outputs",
    "verify_run_plan",
}


def __getattr__(name):
    if name not in _PROTOCOL_EXPORTS:
        raise AttributeError(name)
    from . import protected_protocol

    value = getattr(protected_protocol, name)
    globals()[name] = value
    return value


__all__ = [
    "DeterministicGraderResult",
    "E17Protocol",
    "FrozenProtectedRunPlan",
    "ProtectedBenchmarkSpec",
    "ProtectedGenerationConfig",
    "ProtectedGenerationExample",
    "ProtectedOutputIdentity",
    "ProtectedOutputIntegrityError",
    "ProtectedOutputRecord",
    "ProtectedOutputVerification",
    "ProtectedOutputWriter",
    "analyze_e17",
    "freeze_run_plan",
    "load_benchmark_specs",
    "load_run_plan",
    "preflight_e17",
    "publish_deterministic_rescore",
    "run_protected_predictions",
    "score_protected_outputs",
    "verify_deterministic_rescore",
    "verify_run_plan",
]
