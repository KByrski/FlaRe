import torch


def project_log_scales_(
    log_scales: torch.Tensor,
    *,
    minimum_log_scale: float,
    maximum_log_scale: float,
) -> torch.Tensor:
    """Clamp log-scales in place onto the global [minimum, maximum] bounds."""
    if minimum_log_scale > maximum_log_scale:
        raise ValueError("minimum_log_scale cannot exceed maximum_log_scale")
    if log_scales.ndim != 2:
        raise ValueError("log_scales must have shape [number_of_gaussians, axes]")
    log_scales.clamp_(min=minimum_log_scale, max=maximum_log_scale)
    return log_scales
