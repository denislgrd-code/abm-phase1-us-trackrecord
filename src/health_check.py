"""Controle d'integrite post-execution pour abm_phase1 (NaN, sauts aberrants, synchro dates)."""

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_FILES = [
    ROOT / "data" / "raw" / "panel_weekly.csv",
    ROOT / "data" / "raw" / "external_panel_weekly.csv",
    ROOT / "data" / "raw" / "macro_weekly.csv",
]
HIST_CSV = ROOT / "data" / "tracking" / "history_v02.csv"
ALLOC_CSV = ROOT / "data" / "outputs" / "target_allocation_latest.csv"
MAX_WEEKLY_JUMP = 0.25


def main() -> int:
    errors = []
    warnings = []
    latest_dates = {}

    print("=== HEALTH CHECK — ABM_PHASE1 ===")
    for p in RAW_FILES:
        if not p.exists():
            errors.append(f"Fichier manquant : {p.name}")
            continue
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        last_dt = df.index.max().date()
        latest_dates[p.name] = last_dt
        nan_cols = df.iloc[-1][df.iloc[-1].isna()].index.tolist()
        if nan_cols:
            errors.append(f"{p.name} ({last_dt}) : NaN sur {nan_cols}")
        if len(df) >= 2 and p.name != "macro_weekly.csv":
            ret = (df.iloc[-1] / df.iloc[-2] - 1.0).abs()
            jumps = ret[ret > MAX_WEEKLY_JUMP]
            for col, val in jumps.items():
                warnings.append(f"{p.name} : saut hebdo inhabituel sur {col} ({val*100:.1f}%)")
        print(f"  [OK] {p.name:28s} | Derniere date : {last_dt} | {len(df)} sem. x {df.shape[1]} col.")

    if HIST_CSV.exists():
        h = pd.read_csv(HIST_CSV)
        h_dt = pd.to_datetime(h["date"]).max().date()
        latest_dates["history_v02.csv"] = h_dt
        print(f"  [OK] {'history_v02.csv':28s} | Derniere date : {h_dt} | {len(h)} lignes")
    else:
        errors.append("history_v02.csv introuvable")

    if ALLOC_CSV.exists():
        a = pd.read_csv(ALLOC_CSV)
        a_dt = pd.to_datetime(a["date"]).max().date() if "date" in a.columns else None
        if a_dt:
            latest_dates["target_allocation_latest.csv"] = a_dt
        w_sum = float(a["w_target"].sum()) if "w_target" in a.columns else 0.0
        if not (0.0 <= w_sum <= 1.01):
            errors.append(f"Somme des poids cible incoherente : {w_sum:.4f}")
        print(f"  [OK] {'target_allocation_latest.csv':28s} | Derniere date : {a_dt} | Expo : {w_sum*100:.1f}%")
    else:
        errors.append("target_allocation_latest.csv introuvable")

    if len(set(latest_dates.values())) > 1:
        errors.append(f"Desynchronisation des dates : {latest_dates}")

    for w in warnings:
        print(f"  [WARN] {w}")
    for e in errors:
        print(f"  [ERR]  {e}")

    if errors:
        print("\nSTATUT : ECHEC (ne pas executer d'ordres avant correction).")
        return 1
    print("\nSTATUT : SAIN (donnees synchronisees, pret pour execution).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
