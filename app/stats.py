import math


def percentile(values: list[float], pct: float) -> float:
    """Percentil por interpolação linear.

    Um corte fixo de similaridade muda de modelo para modelo. O percentil
    acompanha a distribuição da própria seção (ou da própria amostra de latência).
    """
    if not values:
        raise ValueError("percentile requires at least one value")
    if pct < 0 or pct > 100:
        raise ValueError("pct must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight
