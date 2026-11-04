"""The main-method context rule, separated from the boundary diagnostic.

This pure selection function does not encode an event or fit an estimator.
Pass its result to the unchanged D10 encoder and inference implementation.
The caller supplies the frozen neural forecast and its public calibration.
"""
from dataclasses import dataclass
from typing import Any, Mapping

@dataclass(frozen=True)
class PublicContext:
    forecast: Any
    radius: Any
    errors: Any
    variance: Any
    policy: Mapping[str, Any]

def select_context(neural_context: PublicContext) -> PublicContext:
    """Retain the neural context, including at a legitimate boundary peak.

    No upper-contact event switches this default to persistence. The separate
    forecast_stress experiment evaluates context replacement and its failures.
    """
    return neural_context
