"""Genere un brief hebdomadaire 1 page (Markdown) et la feuille d'allocation UCITS."""

from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ucits_map import enrich_with_ucits

ROOT = Path(__file__).resolve().parent.parent
ALLOC_CSV = ROOT / "data" / "outputs" / "target_allocation_latest.csv"
HIST_CSV = ROOT / "data" / "tracking" / "history_v02.csv"
OUT_DIR = ROOT / "data" / "outputs"


def main():
    if not ALLOC_CSV.exists():
        raise FileNotFoundError(f"Introuvable : {ALLOC_CSV}")

    alloc = pd.read_csv(ALLOC_CSV)
    sig_date = str(alloc["date"].iloc[0])[:10] if "date" in alloc.columns else "latest"
    alloc = enrich_with_ucits(alloc, "ticker")

    # Ajout explicite de la ligne CASH (XEON) si absente
    w_sum = float(alloc["w_target"].sum())
    cash_w = max(0.0, 1.0 - w_sum)
    if "CASH" not in alloc["ticker"].values:
        cash_row = pd.DataFrame([{
            "ticker": "CASH",
            "regime": "REFUGE",
            "prob_stress": 0.0,
            "w_base": 0.0,
            "w_target": cash_w,
            "isin": "LU0290358497",
            "ticker_eu": "XEON",
            "nom_ucits": "Xtrackers II EUR Overnight (ESTR)",
        }])
        alloc_full = pd.concat([alloc, cash_row], ignore_index=True)
    else:
        alloc_full = alloc.copy()

    # Export CSV UCITS pret a l'emploi
    ucits_csv = OUT_DIR / "target_allocation_ucits_latest.csv"
    alloc_full.to_csv(ucits_csv, index=False)

    # Calcul regime global depuis history_v02.csv
    regime_txt = "N/A"
    mean_stress = 0.0
    if HIST_CSV.exists():
        h = pd.read_csv(HIST_CSV)
        h_v = h[(h["model_version"] == "BLEND_50_50_V0.2_SPREAD") & (h["date"].astype(str).str.startswith(sig_date))]
        if not h_v.empty:
            mean_stress = float(h_v["prob_stress"].mean())
            regime_txt = "CALME" if mean_stress < 0.35 else ("VIGILANCE" if mean_stress < 0.60 else "STRESS ELEVE")

    lines = [
        f"# Brief Hebdomadaire ABM Phase 1 — {sig_date}",
        "",
        f"- **Modèle :** `BLEND_50_50_V0.2_SPREAD` (gelé, bande morte `2,5 %`)",
        f"- **Régime global :** **{regime_txt}** (stress moyen : `{mean_stress:.3f}`)",
        f"- **Exposition cible :** **`{w_sum*100:.1f} %`** | **Cash monétaire (`XEON`) :** **`{cash_w*100:.1f} %`**",
        "",
        "## Allocation Cible Exécutable (UCITS / CTO Europe)",
        "",
        "| Signal | Ticker EU | ISIN | Régime | P(stress) | Cible (%) | Support |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in alloc_full.sort_values("w_target", ascending=False).itertuples():
        p_str = f"{r.prob_stress:.3f}" if pd.notna(getattr(r, "prob_stress", None)) and r.ticker != "CASH" else "—"
        lines.append(
            f"| **{r.ticker}** | `{r.ticker_eu}` | `{r.isin}` | {r.regime} | {p_str} | **{r.w_target*100:.1f} %** | {r.nom_ucits} |"
        )

    lines += [
        "",
        "## Règle d'exécution du lundi",
        "1. Comparer chaque cible ci-dessus au poids actuel dans `dashboard.py`.",
        "2. Ne passer un ordre que si l'écart absolu dépasse **`2,5 %`**.",
        "3. Placer la poche Cash sur `XEON` (`LU0290358497`) plutôt qu'en espèces non rémunérées.",
    ]

    brief_path = OUT_DIR / f"brief_{sig_date}.md"
    brief_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Brief 1 page exporte  -> {brief_path}")
    print(f"[OK] Allocation UCITS CSV  -> {ucits_csv}")


if __name__ == "__main__":
    main()
