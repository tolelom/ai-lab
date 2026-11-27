def mean_squared_error(outputs: list[float], targets: list[float]) -> float:
    squared = [(y - t) ** 2 for y, t in zip(outputs, targets, strict=True)]
    return sum(squared) / len(squared)
