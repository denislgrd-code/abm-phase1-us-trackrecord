from typing import Dict, List

import numpy as np

from .simulator import ABMSimulator, ShockScenario


DEFAULT_SCENARIOS: List[ShockScenario] = [
    ShockScenario(name="Calme", shock_amp=0.0, contagion=0.15, vol_scale=0.8, decay=0.80, feedback=0.01),
    ShockScenario(name="Choc modéré", shock_amp=0.5, contagion=0.30, vol_scale=1.2, decay=0.86, feedback=0.04),
    ShockScenario(name="Contagion forte", shock_amp=0.8, contagion=0.50, vol_scale=1.8, decay=0.92, feedback=0.08),
]


def calibrate_initial_stress(
    prob_stress: float,
    latent_norm: float,
    ref_latent_norm: float,
) -> float:
    """Calibration inverse bornée : évite qu'une norme latente extrême écrase P(stress)."""
    ratio = latent_norm / max(ref_latent_norm, 1e-6)
    ratio_term = float(np.log1p(min(max(0.0, ratio - 1.0), 3.0)))  # logarithmique et plafonné
    raw = 0.2 + 1.8 * float(np.clip(prob_stress, 0.0, 1.0)) + 0.30 * ratio_term
    return float(np.clip(raw, 0.1, 3.0))


def run_whatif_scenarios(
    initial_stress: float,
    horizon_weeks: int = 8,
    n_paths: int = 300,
    seed: int = 42,
    scenarios: List[ShockScenario] | None = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Lance une batterie de scénarios What-If à partir du stress initial estimé."""
    sim = ABMSimulator(seed=seed)
    chosen = scenarios if scenarios is not None else DEFAULT_SCENARIOS
    results: Dict[str, Dict[str, np.ndarray]] = {}
    for sc in chosen:
        results[sc.name] = sim.rollout(
            initial_stress=initial_stress,
            horizon_weeks=horizon_weeks,
            scenario=sc,
            n_paths=n_paths,
        )
    return results
