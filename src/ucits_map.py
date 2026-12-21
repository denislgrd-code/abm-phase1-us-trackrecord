"""Table de correspondance des 11 signaux US + Cash vers des instruments UCITS/ETC executables en Europe."""

UCITS_MAP = {
    "XLK":  {"isin": "IE00BWBXM948", "ticker_eu": "ZPDT", "nom": "SPDR S&P US Tech UCITS (Acc)"},
    "XLE":  {"isin": "IE00BWBXM492", "ticker_eu": "ZPDE", "nom": "SPDR S&P US Energy UCITS (Acc)"},
    "XLF":  {"isin": "IE00BWBXM500", "ticker_eu": "SXLF", "nom": "SPDR S&P US Financials UCITS (Acc)"},
    "XLV":  {"isin": "IE00BWBXM617", "ticker_eu": "ZPDH", "nom": "SPDR S&P US Health Care UCITS (Acc)"},
    "XLI":  {"isin": "IE00BWBXM724", "ticker_eu": "ZPDI", "nom": "SPDR S&P US Industrials UCITS (Acc)"},
    "XLP":  {"isin": "IE00BWBXM385", "ticker_eu": "ZPDS", "nom": "SPDR S&P US Staples UCITS (Acc)"},
    "XLU":  {"isin": "IE00BWBXMB69", "ticker_eu": "SXLU", "nom": "SPDR S&P US Utilities UCITS (Acc)"},
    "XLY":  {"isin": "IE00BWBXM278", "ticker_eu": "SXLY", "nom": "SPDR S&P US Discret. UCITS (Acc)"},
    "TLT":  {"isin": "IE00BD8PGZ49", "ticker_eu": "DTLE", "nom": "iShares $ Treasury 20+yr EUR-H"},
    "HYG":  {"isin": "IE00BF3N7102", "ticker_eu": "IHYE", "nom": "iShares $ High Yield EUR-H"},
    "GLD":  {"isin": "IE00B579F325", "ticker_eu": "SGLD", "nom": "Invesco Physical Gold ETC"},
    "CASH": {"isin": "LU0290358497", "ticker_eu": "XEON", "nom": "Xtrackers II EUR Overnight (ESTR)"},
}


def enrich_with_ucits(df, ticker_col: str = "ticker"):
    out = df.copy()
    out["isin"] = out[ticker_col].map(lambda t: UCITS_MAP.get(str(t), {}).get("isin", "-"))
    out["ticker_eu"] = out[ticker_col].map(lambda t: UCITS_MAP.get(str(t), {}).get("ticker_eu", "-"))
    out["nom_ucits"] = out[ticker_col].map(lambda t: UCITS_MAP.get(str(t), {}).get("nom", "-"))
    return out
