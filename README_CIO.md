# ABM Phase 1 — Pod #1 (US Liquid)
**Note Méthodologique & Gouvernance — Pilotage Automatisé du Risque et Stress-Tests**
*Modèle gelé : `BLEND_50_50_V0.2_SPREAD` | Fréquence : Hebdomadaire (clôture dimanche) | Exécution Europe : Mappée UCITS*

---

## 1. Proposition de Valeur
`abm_phase1` est un moteur de **gestion dynamique du risque** conçu pour une poche liquide américaine (11 ETF sectoriels et défensifs + Cash). Il ne cherche pas à surperformer un indice pur en marché haussier linéaire, mais à **écraser les drawdowns lors des krachs de volatilité et de crédit** tout en restant investi à plus de 90 % en régime normal — sans boîte noire ni ré-optimisation permanente.

---

## 2. Architecture du Moteur (Gelée)

### A. Détection de Régimes de Volatilité (`src/core/engine.py`)
Cible : probabilité que la volatilité réalisée d'un actif sur les **4 prochaines semaines** dépasse son 80ᵉ centile historique (calibré strictement hors-échantillon). Le score final sépare explicitement la dynamique collective de la nervosité propre à l'actif :
$$\text{prob\_stress} = 0{,}50 \times p_{\text{A1+Contagion+Spread}} + 0{,}50 \times p_{\text{A4\_v02}}$$
* **Branche Macro & Contagion (50 %) :** volatilités locales (`4` et `12` sem.), *drawdown* courant, `^VIX`, volatilité moyenne du panel, corrélation moyenne inter-actifs et spread 4 semaines Actions–Obligations (`^GSPC - TLT`).
* **Branche Texture Locale (50 %) :** encodeur convolutif 1D (`TinyEncoder`, `jepa_frozen_v02.pt`) pré-entraîné en auto-supervisé (JEPA) sur `800` trajectoires d'un simulateur d'agents couplés (ABM V0.2), puis **définitivement gelé**.
* **Stress-Tests *What-If* (`src/core/simulator.py`) :** projection sur 8 semaines (`300` trajectoires) sous 3 régimes (`Calme`, `Choc modéré`, `Contagion forte`) permettant d'auditer la vulnérabilité pondérée de n'importe quel portefeuille tiers.

### B. Règle d'Allocation & Exécution (`src/portfolio_engine.py`, `src/ucits_map.py`)
* **Univers (11 ETF + Cash) :** 8 secteurs US (`XLK, XLE, XLF, XLV, XLI, XLP, XLU, XLY`), 3 amortisseurs (`TLT, HYG, GLD`) et poche Cash — mappés en équivalents européens capitalisants (SPDR Sector UCITS, `DTLE`, `IHYE`, `SGLD`, Cash rémunéré sur `XEON` `LU0290358497`).
* **Allocation de base :** *Inverse-Volatility* sur `12` semaines, plafonnée à `15 %` par ligne.
* **Frein progressif :** plein poids tant que `prob_stress <= 0,50`, réduction linéaire jusqu'à un plancher de `25 %` à `prob_stress >= 0,85` (l'exposition libérée bascule en Cash).
* **Bande morte (`2,5 %`) :** aucun ordre n'est généré sous `2,5 %` d'écart par ligne, contenant la rotation autour de `1,9x–2,0x/an` (~`19–20 bps/an` de friction estimée).

---

## 3. Validation Double Hors-Échantillon (26 ans, Net de 10 bps, Cash à 0 %)

Le moteur a été testé à l'aveugle sur deux décennies aux régimes macroéconomiques opposés, avec une hypothèse conservatrice de **Cash rémunéré à `0 %`** :

| Régime & Protocole | Stratégie (11 ETF + Cash) | CAGR | Volatilité | Sharpe | MaxDD | Calmar | Expo moy. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Décennie Haussière (`2015–2026`)**<br>*Train strict `< 2015`* | Buy & Hold (11 ETF) | — | — | `0,993` | `-24,85 %` | `0,385` | `100 %` |
| | Inverse-Vol seul | — | — | `1,032` | `-21,49 %` | `0,411` | `100 %` |
| | **`abm_phase1` (Gelé)** | **`+7,16 %`** | — | **`1,071`** | **`-14,77 %`** | **`0,485`** | **`91,6 %`** |
| **Décennie Perdue (`2000–2010`)**<br>*Reverse OOS — Train strict `2011–2026`* | S&P 500 (`^GSPC`) | `-1,80 %` | `15,65 %` | `-0,12` | `-55,4 %` | `-0,03` | `100 %` |
| | Buy & Hold (11 ETF) | `+4,43 %` | `12,70 %` | `0,35` | `-38,0 %` | `0,12` | `98 %` |
| | Inverse-Vol seul | `+3,89 %` | `11,41 %` | `0,34` | `-33,0 %` | `0,12` | `98 %` |
| | **`abm_phase1` (Reverse OOS)** | **`+4,60 %`** | **`6,39 %`** | **`0,72`** | **`-21,0 %`** | **`0,22`** | **`76 %`** |

* **Précision du signal (`Spearman 4 sem.`) :** `+0,4395` sur le panel interne (`2015–2026`, PR-AUC `0,3568`, ROC-AUC `0,7365`) et **`+0,537`** en moyenne sur `2000–2010` (identifiant les épicentres historiques : `XLF +0,709`, `XLK +0,666`, `HYG +0,628`).
* **Résilience en krach majeur :** Dot-Com (`-21,0 %` vs `-47,1 %` S&P 500), Crise de 2008 (`-16,6 %` vs `-55,4 %` S&P 500), COVID 2020 (drawdown divisé par plus de 2).

---

## 4. Discipline Anti-*P-Hacking* (Pistes Testées et Rejetées)
Toutes les extensions suivantes ont été évaluées sur la même fenêtre gelée et **écartées** faute d'amélioration significative en *block bootstrap* groupé par date :
* Variables macro/structurelles additionnelles : `absorption_ratio`, `credit_spread_4w`, `term_spread` (colinéaires avec `panel_corr_mean` ou dégradant le Brier score).
* Architectures plus complexes : `JEPA V0.3` (5 graines), encodeur multi-actifs `A4_multi_abm`, *fine-tuning* direct et *decay* asymétrique du simulateur.

---

## 5. Limites Structurelles Assumées
1. **Chocs lents de taux (type 2022) :** le moteur excelle sur les krachs rapides de volatilité/crédit, mais reste exposé aux marchés baissiers obligataires lents (`-14,9 %` en 2022), car l'*Inverse-Vol* surpondère la duration (`TLT`) tant que sa volatilité demeure modérée.
2. **Spécificité géographique US :** les tests hors-US (`abm_world`) confirment qu'un copier-coller des capteurs américains (`^VIX`, `^GSPC - TLT`) perd en précision en Europe et au Japon. Toute extension multi-pods ultérieure exigera des capteurs locaux dédiés (spreads souverains, volatilité implicite locale, FX).
3. **Flux de données et profondeur *live* :** l'alimentation actuelle repose sur `yfinance` en phase d'accumulation de *track record*. Un déploiement en mandat ou en outil client nécessitera des flux institutionnels sous licence (FRED/BCE, API courtier ou fournisseur de marché).

---

## 6. Gouvernance & Auditabilité en Production
* **Pipeline automatisé (`src/run_weekly_pipeline.py`) :** exécuté chaque lundi matin (tâche planifiée `ABM_Phase1_Weekly_Track`) avec filtre strict de semaine close (`update_data.py`), contrôle d'intégrité bloquant (`health_check.py`) et génération automatique d'un brief exécutif 1 page (`data/outputs/brief_YYYY-MM-DD.md`).
* **Scellement cryptographique (`data/tracking/audit_seal.csv`) :** chaque exécution archive l'empreinte **SHA-256** de `src/core/engine.py`, `history_v02.csv`, `target_allocation_ucits_latest.csv` et du brief hebdomadaire — garantissant l'immutabilité du code et des signaux dans le temps.
