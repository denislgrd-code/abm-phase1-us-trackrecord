"""
Mise à jour hebdomadaire sécurisée des 3 CSV dans data/raw/ depuis yfinance.
Ne conserve strictement que les semaines closes (<= dernier dimanche passé)
afin d'éviter les semaines partielles créées le lundi matin par Tokyo (^N225) ou Paris (^FCHI).
"""

from pathlib import Path
import pandas as pd
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parent.parent
FILES = [
    ROOT_DIR / "data" / "raw" / "panel_weekly.csv",
    ROOT_DIR / "data" / "raw" / "external_panel_weekly.csv",
    ROOT_DIR / "data" / "raw" / "macro_weekly.csv",
]


def last_closed_sunday() -> pd.Timestamp:
    today = pd.Timestamp.utcnow().tz_localize(None).normalize()
    days_since_sun = (today.weekday() + 1) % 7
    return today - pd.Timedelta(days=days_since_sun)


def refresh_csv(path: Path) -> None:
    if not path.exists():
        print(f"[SKIP] Introuvable : {path}")
        return

    old = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    tickers = list(old.columns)
    last_dt = old.index.max()
    cutoff_sun = last_closed_sunday()
    start_dl = (last_dt - pd.Timedelta(days=90)).strftime("%Y-%m-%d")

    raw = yf.download(tickers, start=start_dl, interval="1d", progress=False, auto_adjust=True)
    if raw.empty:
        print(f"[WARN] Aucune donnée yfinance reçue pour {path.name} — fichier conservé tel quel.")
        return

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        close = raw[["Close"]].copy()
        close.columns = tickers[:1]

    close.index = pd.to_datetime(close.index).tz_localize(None)
    weekly_new = close.resample("W").last().reindex(columns=tickers)

    # Filtre strict : uniquement les semaines closes (<= dernier dimanche)
    weekly_new = weekly_new[(weekly_new.index >= last_dt) & (weekly_new.index <= cutoff_sun)].dropna(how="all")
    if weekly_new.empty:
        print(f"[OK] {path.name:28s} déjà à jour ({last_dt.date()})")
        return

    merged = old.copy()
    for dt, row in weekly_new.iterrows():
        if dt in merged.index:
            merged.loc[dt] = row.combine_first(merged.loc[dt])
        else:
            merged.loc[dt] = row

    merged = merged[merged.index <= cutoff_sun].sort_index()
    merged.to_csv(path)
    print(f"[MAJ] {path.name:27s} : {last_dt.date()} -> {merged.index.max().date()} ({len(merged)} sem.)")


def update_all() -> None:
    print(f"=== MISE À JOUR YFINANCE (cutoff semaine close : {last_closed_sunday().date()}) ===")
    for f in FILES:
        try:
            refresh_csv(f)
        except Exception as e:
            print(f"[ERREUR] {f.name} : {e} — fichier existant conservé.")


if __name__ == "__main__":
    update_all()
