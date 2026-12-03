import numpy as np


def init_cities(n_cities: int, s0: float) -> np.ndarray:
    """Inizializza tutte le città con la stessa popolazione iniziale S0."""
    return np.full(int(n_cities), float(s0), dtype=np.float64)


def run_flips(
    pops: np.ndarray,
    n_steps: int,
    shock_pct: float,
    use_floor: bool,
    s_min: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Esegue n_steps lanci di moneta (+delta% o -delta%) in NumPy vettorizzato."""
    updated = pops.copy()
    delta = shock_pct / 100.0
    shocks = np.where(
        rng.random((int(n_steps), len(updated))) < 0.5,
        1.0 + delta,
        1.0 - delta,
    )

    for t in range(int(n_steps)):
        updated *= shocks[t]
        updated = np.maximum(updated, float(s_min)) if use_floor else np.clip(updated, 1e-300, 1e300)

    return updated


def compute_metrics(pops: np.ndarray, use_floor: bool, s_min: float) -> dict:
    """Ordina le città per rango e calcola gli esponenti di Zipf/Pareto."""
    sorted_pops = np.sort(pops)[::-1]
    ranks = np.arange(1, len(sorted_pops) + 1)

    safe_pops = np.maximum(sorted_pops, 1e-300)
    top_k = max(20, len(safe_pops) // 4)
    slope, _ = np.polyfit(np.log10(ranks[:top_k]), np.log10(safe_pops[:top_k]), 1)
    zeta = max(0.01, -float(slope))

    return {
        "sorted_pops": sorted_pops,
        "ranks": ranks,
        "zeta": zeta,
        "alpha": 1.0 + (1.0 / zeta),
        "on_floor": int(np.sum(sorted_pops <= float(s_min) + 1e-6)) if use_floor else 0,
    }