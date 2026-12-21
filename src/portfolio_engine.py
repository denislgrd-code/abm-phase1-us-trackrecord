"""
abm_phase1 — Moteur d'allocation opérationnel (11 ETF + Cash)
Signal : BLEND_50_50_V0.2_SPREAD (entraîné strictement sur INT_TICKERS < 2014-12-01)
Règle  : Base Inverse-Vol (cap 15%) x Frein progressif [0.50 -> 0.85, floor 25%] + Deadband 2.5%
Sorties: Backtest 2015-2026 (net 10 bps) + Allocation cible live -> data/outputs/target_allocation_latest.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent))
from core.encoder import load_encoder, encode_windows

ROOT_DIR = Path(__file__).resolve().parent.parent
PANEL_CACHE = ROOT_DIR / "data" / "raw" / "panel_weekly.csv"
EXT_PANEL_CACHE = ROOT_DIR / "data" / "raw" / "external_panel_weekly.csv"
MACRO_CACHE = ROOT_DIR / "data" / "raw" / "macro_weekly.csv"
JEPA_V02_CACHE = ROOT_DIR / "data" / "raw" / "jepa_frozen_v02.pt"
OUT_CSV = ROOT_DIR / "data" / "outputs" / "target_allocation_latest.csv"

INT_TICKERS = ["^GSPC", "XLE", "XLF", "XLK", "XLV", "EEM", "TLT", "GLD", "HYG"]
TRADE_TICKERS = ["XLE", "XLF", "XLK", "XLV", "XLI", "XLP", "XLU", "XLY", "TLT", "GLD", "HYG"]

HORIZON_WEEKS = 4
VOL_QUANTILE = 0.80
WINDOW_L = 32
TRAIN_END = "2014-12-01"
TEST_START = "2015-01-01"

# Paramètres opérationnels figés (aucune optimisation sur Test)
MAX_WEIGHT = 0.15
P_START = 0.50       # plein poids en dessous de 0.50
P_FULL = 0.85        # plancher atteint à 0.85
W_FLOOR = 0.25       # plancher relatif d'exposition (25% du poids de base)
DEADBAND = 0.025     # 2.5% d'écart minimum avant de passer un ordre
TX_COST_BPS = 10.0   # 10 bps par rotation de poids


def perf_metrics(rets: pd.Series) -> dict:
    r = rets.dropna().to_numpy(dtype=np.float64)
    if len(r) < 10:
        return {"cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "max_dd": 0.0, "calmar": 0.0}
    eq = np.cumprod(1.0 + r)
    n_years = len(r) / 52.0
    cagr = eq[-1] ** (1.0 / n_years) - 1.0
    vol = np.std(r, ddof=1) * np.sqrt(52.0)
    sharpe = (np.mean(r) * 52.0) / max(vol, 1e-8)
    peak = np.maximum.accumulate(eq)
    max_dd = float(np.min(eq / peak - 1.0))
    calmar = cagr / max(abs(max_dd), 1e-8)
    return {"cagr": float(cagr), "vol": float(vol), "sharpe": float(sharpe), "max_dd": max_dd, "calmar": float(calmar)}


def compute_contagion(p_int: pd.DataFrame) -> pd.DataFrame:
    r_int = p_int[INT_TICKERS].pct_change(1).fillna(0.0)
    panel_vol_mean = r_int.rolling(4, min_periods=2).std().mean(axis=1).fillna(0.0)

    arr = r_int.to_numpy(dtype=np.float64)
    T, N = arr.shape
    corr_mean = np.zeros(T, dtype=np.float64)
    iu = np.triu_indices(N, k=1)
    for t in range(12, T):
        win = arr[t - 11 : t + 1]
        std = win.std(axis=0)
        if np.all(std > 1e-12):
            cmat = np.corrcoef(win, rowvar=False)
            corr_mean[t] = float(np.nanmean(np.nan_to_num(cmat[iu], nan=0.0)))
    eq_bond_spread_4w = (p_int["^GSPC"].pct_change(4) - p_int["TLT"].pct_change(4)).fillna(0.0)

    return pd.DataFrame(
        {
            "panel_vol_mean": panel_vol_mean,
            "panel_corr_mean": corr_mean,
            "eq_bond_spread_4w": eq_bond_spread_4w,
        },
        index=p_int.index,
    )


def cap_normalize(w: np.ndarray, cap: float) -> np.ndarray:
    w = np.maximum(w, 0.0)
    s = w.sum()
    if s <= 1e-12:
        return np.zeros_like(w)
    w = w / s
    for _ in range(10):
        over = w > cap + 1e-12
        if not np.any(over):
            break
        excess = np.sum(w[over] - cap)
        w[over] = cap
        under = ~over
        if not np.any(under) or np.sum(w[under]) <= 1e-12:
            break
        w[under] += excess * (w[under] / np.sum(w[under]))
    return w


def build_asset_records(p_all: pd.DataFrame, vix_s: pd.Series, cont_df: pd.DataFrame, tickers: list[str], enc, device):
    recs = {}
    for tk in tickers:
        s = p_all[tk].dropna()
        ret_1w = s.pct_change(1).fillna(0.0)
        ret_next = ret_1w.shift(-1)  # NaN uniquement sur la dernière semaine (live)
        ret_12w = s.pct_change(12).fillna(0.0)
        dd = (s / s.cummax()) - 1.0
        vol_4w = ret_1w.rolling(4, min_periods=2).std().fillna(0.0)
        vol_12w = ret_1w.rolling(12, min_periods=4).std().fillna(0.0)

        tr_mask = np.asarray(s.index < TEST_START)
        r_arr = ret_1w.to_numpy(dtype=np.float32)
        T = len(s)
        fut_vol = np.full(T, np.nan, dtype=np.float32)
        for t in range(T - HORIZON_WEEKS):
            fut_vol[t] = float(np.std(r_arr[t + 1 : t + 1 + HORIZON_WEEKS]))

        tr_valid = tr_mask & np.isfinite(fut_vol)
        thresh = float(np.quantile(fut_vol[tr_valid], VOL_QUANTILE))
        y_future = (fut_vol >= thresh).astype(np.int32)

        ch0_raw = ret_12w.to_numpy(dtype=np.float32)
        ch0 = (ch0_raw - float(ch0_raw[tr_mask].mean())) / max(float(ch0_raw[tr_mask].std()), 0.05)
        vol_arr = vol_12w.to_numpy(dtype=np.float32)
        vol_exc = np.maximum(0.0, vol_arr - float(np.median(vol_arr[tr_mask])))
        ch1 = vol_exc / max(float(vol_exc[tr_mask].std()), 0.01)
        obs = np.stack([ch0, ch1], axis=0)

        valid_idx = np.arange(WINDOW_L, T)  # inclut la toute dernière semaine (live)
        windows = np.stack([obs[:, t - WINDOW_L : t] for t in valid_idx], axis=0)
        latents = encode_windows(enc, windows, device)

        v_dates = s.index[valid_idx]
        vix_a = vix_s.reindex(v_dates).ffill().fillna(0.0).to_numpy(dtype=np.float32)
        ct_a = cont_df.reindex(v_dates).ffill().fillna(0.0).to_numpy(dtype=np.float32)

        x_a1 = np.column_stack([
            vol_4w.iloc[valid_idx].to_numpy(dtype=np.float32),
            vol_12w.iloc[valid_idx].to_numpy(dtype=np.float32),
            ret_12w.iloc[valid_idx].to_numpy(dtype=np.float32),
            dd.iloc[valid_idx].to_numpy(dtype=np.float32),
            vix_a,
        ])
        x_a1_ct = np.concatenate([x_a1, ct_a], axis=1)
        x_a4 = np.concatenate([x_a1, latents], axis=1)

        recs[tk] = {
            "dates": v_dates,
            "y": y_future[valid_idx],
            "vol_12w": vol_12w.iloc[valid_idx].to_numpy(dtype=np.float64),
            "ret_next": ret_next.iloc[valid_idx].to_numpy(dtype=np.float64),
            "x_a1": x_a1,
            "x_a1_ct": x_a1_ct,
            "x_a4": x_a4,
        }
    return recs


def simulate_portfolio(dates, ret_mat, target_w_mat, deadband: float, cost_bps: float):
    T, N = target_w_mat.shape
    cost_rate = cost_bps / 10000.0
    w_curr = target_w_mat[0].copy()
    rets = np.zeros(T, dtype=np.float64)
    turns = np.zeros(T, dtype=np.float64)
    cash_hist = np.zeros(T, dtype=np.float64)

    for t in range(T):
        w_tgt = target_w_mat[t]
        if t == 0:
            w_new = w_tgt.copy()
            dw = 0.0
        else:
            w_new = w_curr.copy()
            diff = np.abs(w_tgt - w_curr)
            move = diff >= deadband
            w_new[move] = w_tgt[move]
            if w_new.sum() > 1.0:
                w_new = w_new / w_new.sum()
            dw = float(np.sum(np.abs(w_new - w_curr)))

        rets[t] = float(np.sum(w_new * ret_mat[t])) - cost_rate * dw
        turns[t] = dw
        cash_hist[t] = max(0.0, 1.0 - float(w_new.sum()))
        w_curr = w_new

    ann_turn = float(np.sum(turns) / (T / 52.0))
    return pd.Series(rets, index=dates), ann_turn, float(np.mean(cash_hist))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_int = pd.read_csv(PANEL_CACHE, index_col=0, parse_dates=True)
    p_ext = pd.read_csv(EXT_PANEL_CACHE, index_col=0, parse_dates=True)
    p_all = pd.concat([p_int, p_ext], axis=1).loc[:, lambda d: ~d.columns.duplicated()].sort_index()
    macro = pd.read_csv(MACRO_CACHE, index_col=0, parse_dates=True).reindex(p_all.index).ffill()
    vix = macro["^VIX"].fillna(macro["^VIX"].median())

    cont_df = compute_contagion(p_int)
    enc = load_encoder(JEPA_V02_CACHE, device)

    all_tks = sorted(set(INT_TICKERS + TRADE_TICKERS))
    recs = build_asset_records(p_all, vix, cont_df, all_tks, enc, device)

    # Entraînement strict sur INT_TICKERS et dates < 2014-12-01 (zéro overlap sur 2015)
    X_ct_tr, X_a4_tr, y_tr = [], [], []
    for tk in INT_TICKERS:
        d = recs[tk]
        m = np.asarray(d["dates"] < TRAIN_END)
        X_ct_tr.append(d["x_a1_ct"][m])
        X_a4_tr.append(d["x_a4"][m])
        y_tr.append(d["y"][m])

    sc_ct, sc_a4 = StandardScaler(), StandardScaler()
    clf_ct = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced").fit(sc_ct.fit_transform(np.vstack(X_ct_tr)), np.concatenate(y_tr))
    clf_a4 = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced").fit(sc_a4.fit_transform(np.vstack(X_a4_tr)), np.concatenate(y_tr))

    # Alignement des séries Test (>= 2015-01-01) pour les 11 ETF tradables
    prob_ct_df, prob_a4_df, prob_bl_df, vol_df, retn_df = {}, {}, {}, {}, {}
    for tk in TRADE_TICKERS:
        d = recs[tk]
        m = np.asarray(d["dates"] >= TEST_START)
        dt = d["dates"][m]
        p_ct = clf_ct.predict_proba(sc_ct.transform(d["x_a1_ct"][m]))[:, 1]
        p_a4 = clf_a4.predict_proba(sc_a4.transform(d["x_a4"][m]))[:, 1]
        prob_ct_df[tk] = pd.Series(p_ct, index=dt)
        prob_a4_df[tk] = pd.Series(p_a4, index=dt)
        prob_bl_df[tk] = pd.Series(0.50 * p_ct + 0.50 * p_a4, index=dt)
        vol_df[tk] = pd.Series(d["vol_12w"][m], index=dt)
        retn_df[tk] = pd.Series(d["ret_next"][m], index=dt)

    P_bl = pd.DataFrame(prob_bl_df).dropna()
    P_ct = pd.DataFrame(prob_ct_df).reindex(P_bl.index)
    P_a4 = pd.DataFrame(prob_a4_df).reindex(P_bl.index)
    V_df = pd.DataFrame(vol_df).reindex(P_bl.index)
    R_df = pd.DataFrame(retn_df).reindex(P_bl.index)

    # Construction des matrices de poids cibles (y compris la dernière date live)
    T_all, N = P_bl.shape
    w_ew = np.full((T_all, N), 1.0 / N)
    w_iv = np.zeros((T_all, N))
    w_lin = np.zeros((T_all, N))
    w_op = np.zeros((T_all, N))

    for t in range(T_all):
        vols = np.maximum(V_df.iloc[t].to_numpy(dtype=np.float64), 0.005)
        base_iv = cap_normalize(1.0 / vols, MAX_WEIGHT)
        p = P_bl.iloc[t].to_numpy(dtype=np.float64)

        # Règle Phase 16 (frein linéaire sans seuil sur EW)
        m_lin = np.clip(1.0 - 0.75 * p, W_FLOOR, 1.0)
        w_lin[t] = (1.0 / N) * m_lin

        # Règle opérationnelle : plein poids <= 0.50, frein linéaire 0.50->0.85 jusqu'à 25%
        ramp = np.clip((p - P_START) / (P_FULL - P_START), 0.0, 1.0)
        m_op = 1.0 - (1.0 - W_FLOOR) * ramp
        w_iv[t] = base_iv
        w_op[t] = base_iv * m_op

    # Backtest strict sur les dates où ret_next est connu (hors dernière semaine live)
    bt_mask = R_df.notna().all(axis=1).to_numpy()
    bt_dates = P_bl.index[bt_mask]
    R_mat = R_df.loc[bt_mask].to_numpy(dtype=np.float64)

    print(f"=== BACKTEST OPÉRATIONNEL 11 ETF + CASH ({bt_dates[0].date()} -> {bt_dates[-1].date()}, frais={TX_COST_BPS:.0f} bps) ===")
    print(f"  {'Stratégie':40s} | {'CAGR':>6s} | {'Vol':>6s} | {'Sharpe':>6s} | {'MaxDD':>7s} | {'Calmar':>6s} | {'Turn/an':>7s} | {'Cash moy':>8s}")
    print("  " + "-" * 105)
    for name, w_mat, db in [
        ("1. Buy & Hold Équipondéré (11 ETF)",       w_ew[bt_mask],  0.0),
        ("2. Inverse-Vol seul (cap 15%, db 2.5%)", w_iv[bt_mask],  DEADBAND),
        ("3. Phase 16 linéaire (EW, sans seuil)",  w_lin[bt_mask], 0.0),
        ("4. BLEND + InvVol + Seuil + db 2.5%",    w_op[bt_mask],  DEADBAND),
    ]:
        ser, turn, cash_m = simulate_portfolio(bt_dates, R_mat, w_mat, deadband=db, cost_bps=TX_COST_BPS)
        m = perf_metrics(ser)
        print(
            f"  {name:40s} | {m['cagr']*100:+5.2f}% | {m['vol']*100:5.2f}% | {m['sharpe']:6.3f} | "
            f"{m['max_dd']*100:+6.2f}% | {m['calmar']:6.3f} | {turn:6.2f}x | {cash_m*100:7.1f}%"
        )

    # Sortie opérationnelle pour la dernière date disponible (live)
    last_dt = P_bl.index[-1]
    rows = []
    for j, tk in enumerate(TRADE_TICKERS):
        p_b = float(P_bl.iloc[-1, j])
        w_base = float(w_iv[-1, j])
        w_tgt = float(w_op[-1, j])
        status = "CALME" if p_b <= P_START else ("STRESS" if p_b >= P_FULL else "VIGILANCE")
        rows.append({
            "date": str(last_dt.date()),
            "ticker": tk,
            "prob_a1_ct": round(float(P_ct.iloc[-1, j]), 4),
            "prob_a4": round(float(P_a4.iloc[-1, j]), 4),
            "prob_stress": round(p_b, 4),
            "regime": status,
            "vol_12w_ann": round(float(V_df.iloc[-1, j] * np.sqrt(52.0)), 4),
            "w_base_iv": round(w_base, 4),
            "w_target": round(w_tgt, 4),
        })

    out_df = pd.DataFrame(rows).sort_values("w_target", ascending=False).reset_index(drop=True)
    cash_w = max(0.0, 1.0 - out_df["w_target"].sum())
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)

    print(f"\n=== ALLOCATION CIBLE LIVE ({last_dt.date()}) — EXPOSITION TOTALE : {(1-cash_w)*100:.1f}% | CASH : {cash_w*100:.1f}% ===")
    print(f"  {'ETF':6s} | {'Régime':9s} | {'p_Blend':>7s} ({'A1+Ct':>5s}/{'A4':>5s}) | {'Vol ann':>7s} | {'Base IV':>7s} -> {'Cible':>7s}")
    print("  " + "-" * 72)
    for _, r in out_df.iterrows():
        print(
            f"  {r['ticker']:6s} | {r['regime']:9s} | {r['prob_stress']:7.3f} ({r['prob_a1_ct']:.2f}/{r['prob_a4']:.2f}) | "
            f"{r['vol_12w_ann']*100:6.1f}% | {r['w_base_iv']*100:6.1f}% -> {r['w_target']*100:6.1f}%"
        )
    print(f"  {'CASH':6s} | {'REFUGE':9s} | {'—':>7s} {'':13s} | {'0.0%':>7s} | {'0.0%':>7s} -> {cash_w*100:6.1f}%")
    print(f"\nExporté : {OUT_CSV}")


if __name__ == "__main__":
    main()
