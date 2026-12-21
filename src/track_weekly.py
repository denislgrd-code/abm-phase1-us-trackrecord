import subprocess
import sys
from pathlib import Path
import pandas as pd

sys.path.append("src")
from update_data import update_all
from core.engine import RiskEngine

INT_TICKERS = ["^GSPC", "XLE", "XLF", "XLK", "XLV", "EEM", "TLT", "GLD", "HYG"]
EXT_TICKERS = ["XLI", "XLP", "XLU", "XLY", "^FCHI", "^N225", "USO", "SLV"]
CKPT_V02 = Path("data/raw/jepa_frozen_v02.pt")
HISTORY_PATH = Path("data/tracking/history_v02.csv")
ALLOC_LATEST = Path("data/outputs/target_allocation_latest.csv")
ALLOC_HISTORY = Path("data/tracking/allocation_history.csv")


def main():
    # 1. Rafraîchissement des prix hebdomadaires
    update_all()

    # 2. Scoring BLEND_50_50_V0.2_SPREAD & archivage paper tracking
    p_int = pd.read_csv("data/raw/panel_weekly.csv", index_col=0, parse_dates=True)
    p_ext = pd.read_csv("data/raw/external_panel_weekly.csv", index_col=0, parse_dates=True)
    p_all = pd.concat([p_int, p_ext], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
    m = pd.read_csv("data/raw/macro_weekly.csv", index_col=0, parse_dates=True).reindex(p_all.index).ffill()
    vix = m["^VIX"].fillna(m["^VIX"].median())

    eng = RiskEngine(CKPT_V02, blend_weight_a4=0.50)
    eng.fit(p_int, vix, INT_TICKERS)
    df_new = eng.analyze_panel(
        p_all,
        vix,
        INT_TICKERS + EXT_TICKERS,
        export_dir=Path("data/outputs"),
        report_name="panel_risk_report_blend",
    )
    df_new["model_version"] = "BLEND_50_50_V0.2_SPREAD"

    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if HISTORY_PATH.exists():
        df_old = pd.read_csv(HISTORY_PATH)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
        df_all = df_all.drop_duplicates(subset=["date", "ticker", "model_version"], keep="last")
    else:
        df_all = df_new

    df_all = df_all.sort_values(["date", "prob_stress"], ascending=[True, False]).reset_index(drop=True)
    df_all.to_csv(HISTORY_PATH, index=False)

    print(f"\n=== PAPER TRACKING ARCHIVÉ -> {HISTORY_PATH} ===")
    print(f"Version : BLEND_50_50_V0.2_SPREAD | Date : {df_new['date'].iloc[0]} ({len(df_new)} actifs) | Total : {len(df_all)} lignes")

    # 3. Calcul & archivage de l'allocation cible (11 ETF + Cash)
    print("\n=== CALCUL ALLOCATION CIBLE (11 ETF + CASH) ===")
    subprocess.run([sys.executable, "src/portfolio_engine.py"], check=True)

    if ALLOC_LATEST.exists():
        df_al = pd.read_csv(ALLOC_LATEST)
        if ALLOC_HISTORY.exists():
            df_ah = pd.concat([pd.read_csv(ALLOC_HISTORY), df_al], ignore_index=True)
            df_ah = df_ah.drop_duplicates(subset=["date", "ticker"], keep="last")
        else:
            df_ah = df_al
        df_ah.sort_values(["date", "w_target"], ascending=[True, False]).to_csv(ALLOC_HISTORY, index=False)
        print(f"Historique d'allocation archivé -> {ALLOC_HISTORY} ({len(df_ah)} lignes)")


if __name__ == "__main__":
    main()
