from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class ShockScenario:
    """Paramètres d'un scénario de stress injecté dans l'ABM."""
    name: str
    shock_amp: float = 0.0      # amplitude du choc initial sur la tension
    contagion: float = 0.25     # couplage entre agents (0 = indépendant, 1 = fort)
    vol_scale: float = 1.0      # multiplicateur de volatilité exogène
    decay: float = 0.85         # persistance de la charge allostatique par pas de temps
    feedback: float = 0.05      # légère amplification systémique quand la moyenne monte


class ABMSimulator:
    """Simulateur ABM stable de charge allostatique et de contagion pour le mode What-If."""

    def __init__(self, n_agents: int = 32, seed: int = 42):
        self.n_agents = n_agents
        self.rng = np.random.default_rng(seed)

    def rollout(
        self,
        initial_stress: float,
        horizon_weeks: int,
        scenario: ShockScenario,
        n_paths: int = 200,
    ) -> Dict[str, np.ndarray]:
        """Projette n_paths trajectoires de stress latent à partir d'un état initial estimé."""
        paths = np.zeros((n_paths, horizon_weeks + 1), dtype=np.float32)
        paths[:, 0] = float(np.clip(initial_stress, 0.0, 5.0))

        for p in range(n_paths):
            agents = np.clip(
                initial_stress + self.rng.normal(0.0, 0.10, size=self.n_agents),
                0.0,
                5.0,
            )
            if scenario.shock_amp > 0.0:
                agents = np.clip(agents + scenario.shock_amp, 0.0, 5.0)

            for t in range(1, horizon_weeks + 1):
                mean_stress = float(np.mean(agents))
                exog = self.rng.normal(0.0, 0.08 * scenario.vol_scale, size=self.n_agents)
                # Relaxation vers la moyenne (contagion) + léger feedback non-linéaire
                diffusion = scenario.contagion * (mean_stress - agents)
                systemic = scenario.feedback * mean_stress
                agents = scenario.decay * agents + diffusion + systemic + exog
                agents = np.clip(agents, 0.0, 5.0)
                paths[p, t] = float(np.mean(agents))

        return {
            "paths": paths,
            "p10": np.percentile(paths, 10, axis=0),
            "p50": np.percentile(paths, 50, axis=0),
            "p90": np.percentile(paths, 90, axis=0),
        }
