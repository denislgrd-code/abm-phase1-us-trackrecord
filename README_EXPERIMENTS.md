# Journal des expériences — ABM-JEPA (Phase 1 & essais Phase 2)

## Baseline figée en production (paper tracking)
- **Modèle** : `BLEND_50_50_V0.2_SPREAD` (`50%` A1 + Contagion + Spread `^GSPC - TLT` / `50%` A4_v02)
- **Suivi hebdomadaire** : `src/track_weekly.py` → `data/tracking/history_v02.csv`
- **Référence audit strict (2015–2026)** :
  - Interne (9 actifs) : `PR-AUC=0.3585 | ROC-AUC=0.7378 | Sp4w=+0.4428 | Sp8w=+0.4511`
  - Externe (8 actifs) : `PR-AUC=0.3574 | ROC-AUC=0.6972 | Sp4w=+0.2673 | Sp8w=+0.2533`

## Expériences archivées (`src/archive_audits/`) — Rejetées
| Script | Hypothèse testée | Résultat / Motif de rejet |
| :--- | :--- | :--- |
| `audit_abm_asym.py` | Mémoire de stress asymétrique (`decay+0.08`) dans l'ABM mono-actif | Dégradation globale interne et externe (`A4_asym` PR-AUC=0.3505 / 0.3387 vs 0.3603 / 0.3520). |
| `audit_jepa_multi.py` | Encodeur 5x32 (local + contagion) pré-entraîné sur réel `<2015` (5812 fenêtres) | Gain de Spearman externe (+0.2504 vs +0.2210), mais forte chute de PR-AUC (0.3295 / 0.3363). |
| `audit_abm_multi_sim.py` / `_v2.py` | Simulateur ABM multi-actifs (9 actifs) calibré sur faits stylisés `<2015` | Validé sur `vol_hebdo_med` (0.0226), `kurtosis` (3.34), clustering et corrélations ; spread 4w plus pointu. |
| `audit_jepa_multi_abm.py` | Encodeur 5x32 pré-entraîné sur 38 880 fenêtres synthétiques ABM v2 | Inférieur à `A4_v02` et au blend V0.2 sur toutes les métriques (PR-AUC blend 0.3503 / 0.3511). |

## Règle de discipline
- Ne pas modifier `src/core/` tant qu'un nouveau candidat ne bat pas nettement `BLEND_50_50_V0.2_SPREAD` sur les deux panels (`PR-AUC` et `Spearman`).
- Laisser `history_v02.csv` accumuler des données *out-of-time* en 2027+.
