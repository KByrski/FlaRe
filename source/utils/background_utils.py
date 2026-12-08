import numpy as np


def sample_training_background(
    *,
    iteration,
    rng,
    transparent_random_enabled,
    opaque_random_enabled,
    opaque_probability,
    opaque_minimum,
    opaque_maximum,
    opaque_end_iteration,
):
    """Return an RGB training background, or ``None`` for the fixed one.

    Transparent-image augmentation retains the historical independent RGB
    sampling.  Opaque-image coverage augmentation instead samples one neutral
    gray value so that residual transmittance is exposed without injecting a
    chromatic target bias.
    """
    if transparent_random_enabled:
        return rng.random(3).astype(np.float32)

    within_schedule = (
        opaque_end_iteration < 0 or iteration <= opaque_end_iteration
    )
    if not opaque_random_enabled or not within_schedule:
        return None
    if rng.random() >= opaque_probability:
        return None

    gray = np.float32(rng.uniform(opaque_minimum, opaque_maximum))
    return np.full(3, gray, dtype=np.float32)
