import math

import torch


class AllMaskedError(ValueError):
    pass


def temperature_distribution(
    logits: torch.Tensor,
    temperature: float,
    allowed: torch.Tensor | None = None,
) -> torch.Tensor:
    if logits.ndim != 1:
        raise ValueError("logits must be one-dimensional")

    values = logits.detach().to(dtype=torch.float32)
    if allowed is not None:
        allowed = allowed.to(device=values.device, dtype=torch.bool)
        if allowed.shape != values.shape:
            raise ValueError("mask and logits must have the same shape")
        if not bool(allowed.any()):
            raise AllMaskedError("grammar masked every token")
        values = values.masked_fill(~allowed, float("-inf"))

    if temperature == 0:
        probs = torch.zeros_like(values)
        probs[torch.argmax(values)] = 1.0
        return probs
    if temperature < 0:
        raise ValueError("temperature cannot be negative")

    scaled = values / temperature
    log_probs = scaled - torch.logsumexp(scaled, dim=0)
    return torch.exp(log_probs)


def nucleus_size(
    probabilities: torch.Tensor,
    top_p: float,
    support_size: int | None = None,
) -> int:
    if probabilities.ndim != 1:
        raise ValueError("probabilities must be one-dimensional")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if not torch.isfinite(probabilities).all() or bool((probabilities < 0).any()):
        raise ValueError("probabilities must be finite and non-negative")

    total = float(probabilities.sum())
    if total <= 0:
        raise AllMaskedError("probability mass is zero")

    if top_p == 1.0:
        if support_size is not None:
            return support_size
        return int((probabilities > 0).sum())

    ordered = torch.sort(probabilities, descending=True).values
    cumulative = torch.cumsum(ordered, dim=0)
    threshold = top_p * cumulative[-1]
    return int(torch.searchsorted(cumulative, threshold, right=False)) + 1


def entropy(probabilities: torch.Tensor) -> float:
    positive = probabilities[probabilities > 0].to(torch.float32)
    if positive.numel() == 0:
        raise AllMaskedError("entropy is undefined for zero mass")
    return float(-(positive * torch.log(positive)).sum())


def total_variation(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.shape != right.shape:
        raise ValueError("distributions must have the same shape")
    return float(
        0.5 * torch.abs(left.to(torch.float32) - right.to(torch.float32)).sum()
    )


def nucleus_mask(probabilities: torch.Tensor, top_p: float) -> torch.Tensor:
    keep = nucleus_size(probabilities, top_p)
    order = torch.argsort(probabilities, descending=True, stable=True)
    mask = torch.zeros_like(probabilities, dtype=torch.bool)
    mask[order[:keep]] = True
    return mask


def _nucleus_sizes(
    probabilities: torch.Tensor,
    top_ps: list[float],
    support_size: int,
) -> dict[float, int]:
    if support_size == 1:
        return {top_p: 1 for top_p in top_ps}

    ordered = torch.sort(probabilities, descending=True).values
    cumulative = torch.cumsum(ordered, dim=0)
    total = cumulative[-1]
    sizes = {}
    for top_p in top_ps:
        if top_p == 1.0:
            sizes[top_p] = support_size
        else:
            threshold = top_p * total
            sizes[top_p] = (
                int(torch.searchsorted(cumulative, threshold, right=False)) + 1
            )
    return sizes


def step_grid(
    logits: torch.Tensor,
    allowed: torch.Tensor,
    temperatures: list[float],
    top_ps: list[float],
) -> list[dict]:
    allowed = allowed.to(dtype=torch.bool, device=logits.device)
    n_allowed = int(allowed.sum())
    if n_allowed == 0:
        raise AllMaskedError("grammar masked every token")

    all_allowed = n_allowed == logits.numel()
    needed_temperatures = set(temperatures) | {0.7, 1.0, 1.3}
    free_by_temperature = {
        value: temperature_distribution(logits, value) for value in needed_temperatures
    }
    if all_allowed:
        constrained_by_temperature = free_by_temperature
    else:
        constrained_by_temperature = {
            value: temperature_distribution(logits, value, allowed)
            for value in needed_temperatures
        }
    free_at_one = free_by_temperature[1.0]
    constrained_at_one = constrained_by_temperature[1.0]
    z_t = float(free_at_one[allowed].sum())
    sens_free = total_variation(
        free_by_temperature[0.7],
        free_by_temperature[1.3],
    )
    sens_cons = total_variation(
        constrained_by_temperature[0.7],
        constrained_by_temperature[1.3],
    )
    same_top1 = int(torch.argmax(free_at_one)) == int(torch.argmax(constrained_at_one))

    rows = []
    for temperature in temperatures:
        free = free_by_temperature[temperature]
        constrained = constrained_by_temperature[temperature]
        free_support = 1 if temperature == 0 else logits.numel()
        cons_support = 1 if temperature == 0 else n_allowed
        h_cons = entropy(constrained)
        free_sizes = _nucleus_sizes(free, top_ps, free_support)
        if all_allowed:
            constrained_sizes = free_sizes
        else:
            constrained_sizes = _nucleus_sizes(
                constrained[allowed],
                top_ps,
                cons_support,
            )

        for top_p in top_ps:
            k_free = free_sizes[top_p]
            k_cons = constrained_sizes[top_p]
            rows.append(
                {
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "Z_t": z_t,
                    "n_allowed": n_allowed,
                    "forced": n_allowed == 1,
                    "k_free": k_free,
                    "k_cons": k_cons,
                    "collapse": k_cons == 1,
                    "retention": k_cons / n_allowed,
                    "H_cons": h_cons,
                    "eff_vocab": math.exp(h_cons),
                    "sens_cons": sens_cons,
                    "sens_free": sens_free,
                    "top1_prob_cons": float(constrained.max()),
                    "top1_prob_free": float(free.max()),
                    "same_top1": same_top1,
                }
            )
    return rows
