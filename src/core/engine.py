import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .encoder import TinyEncoder, encode_ensemble, load_ensemble
from .features import build_asset_features
from .whatif import calibrate_initial_stress, run_whatif_scenarios


def compute_contagion_features(panel_int: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """Calcule trois indicateurs causaux de contagion croisée sur le panel interne."""
    valid_t = [t for t in tickers if t in panel_int.columns]
    rets = panel_int[valid_t].pct_change(1).fillna(0.0)

    # 1. Volatilité moyenne du panel (4 semaines)
    panel_vol_mean = rets.rolling(4).std().mean(axis=1).fillna(0.0)

    # 2. Corrélation moyenne par paires (12 semaines glissantes)
    n = len(valid_t)
    corr_vals = []
    idx = rets.index
    for i in range(len(idx)):
        if i < 12 or n < 2:
            corr_vals.append(0.0)
            continue
        sub = rets.iloc[i - 11 : i + 1].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.corrcoef(sub, rowvar=False)
        c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
        tri = c[np.triu_indices(n, k=1)]
        corr_vals.append(float(np.mean(tri)))
    panel_corr_mean = pd.Series(corr_vals, index=idx, name="panel_corr_mean")

    # 3. Spread actions/obligations 4 semaines (^GSPC - TLT)
    if "^GSPC" in panel_int.columns and "TLT" in panel_int.columns:
        gspc_4w = panel_int["^GSPC"].pct_change(4).fillna(0.0)
        tlt_4w = panel_int["TLT"].pct_change(4).fillna(0.0)
        eq_bond_spread_4w = gspc_4w - tlt_4w
    else:
        eq_bond_spread_4w = pd.Series(0.0, index=idx)

    return pd.DataFrame(
        {
            "panel_vol_mean": panel_vol_mean,
            "panel_corr_mean": panel_corr_mean,
            "eq_bond_spread_4w": eq_bond_spread_4w,
        },
        index=idx,
    )


class RiskEngine:
    """Moteur unifié ABM-JEPA : Blend 50/50 (A1+Contagion+Spread & A4_v02) + simulation What-If."""

    def __init__(
        self,
        jepa_ckpts: Union[Path, List[Path]],
        window_l: int = 32,
        horizon_weeks: int = 4,
        vol_quantile: float = 0.80,
        split_date: str = "2015-01-01",
        blend_weight_a4: float = 0.50,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.window_l = window_l
        self.horizon_weeks = horizon_weeks
        self.vol_quantile = vol_quantile
        self.split_date = split_date
        self.blend_weight_a4 = float(np.clip(blend_weight_a4, 0.0, 1.0))

        ckpt_list = [jepa_ckpts] if isinstance(jepa_ckpts, Path) else list(jepa_ckpts)
        self.encoders: List[TinyEncoder] = load_ensemble(ckpt_list, self.device)

        self.scaler_a1_ct = StandardScaler()
        self.clf_a1_ct = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")

        self.scaler_a4 = StandardScaler()
        self.clf_a4 = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")

        self.contagion_df: Optional[pd.DataFrame] = None
        self.ref_latent_norm: float = 1.0
        self._fitted = False

    def fit(self, panel: pd.DataFrame, vix: pd.Series, tickers: List[str]) -> None:
        self.contagion_df = compute_contagion_features(panel, tickers)

        X_a1_list, X_ct_list, lat_list, y_tr, norm_tr = [], [], [], [], []
        for ticker in tickers:
            if ticker not in panel.columns:
                continue
            item = build_asset_features(
                price=panel[ticker],
                vix=vix,
                window_l=self.window_l,
                horizon_weeks=self.horizon_weeks,
                vol_quantile=self.vol_quantile,
                split_date=self.split_date,
                require_future_target=True,
            )
            if item is None:
                continue
            mask = np.asarray(item["dates"] < self.split_date) & item["can_train"]
            if mask.sum() == 0:
                continue
            d_m = item["dates"][mask]
            c_feat = self.contagion_df.reindex(d_m).ffill().fillna(0.0).to_numpy(dtype=np.float32)
            mean_lat, norm_med = encode_ensemble(self.encoders, item["windows"][mask], self.device)

            X_a1_list.append(item["x_a1"][mask])
            X_ct_list.append(c_feat)
            lat_list.append(mean_lat)
            y_tr.append(item["y"][mask])
            norm_tr.append(norm_med)

        X_a1_arr = np.vstack(X_a1_list)
        X_ct_arr = np.vstack(X_ct_list)
        lat_arr = np.vstack(lat_list)
        y_tr_arr = np.concatenate(y_tr)
        norm_tr_arr = np.concatenate(norm_tr)

        X_a1_ct = np.concatenate([X_a1_arr, X_ct_arr], axis=1)
        X_a4 = np.concatenate([X_a1_arr, lat_arr], axis=1)

        self.ref_latent_norm = float(np.median(norm_tr_arr))
        self.clf_a1_ct.fit(self.scaler_a1_ct.fit_transform(X_a1_ct), y_tr_arr)
        self.clf_a4.fit(self.scaler_a4.fit_transform(X_a4), y_tr_arr)
        self._fitted = True

    def analyze_asset(
        self,
        price: pd.Series,
        vix: pd.Series,
        ticker: str,
        whatif_horizon: int = 8,
        n_paths: int = 300,
    ) -> Dict[str, object]:
        if not self._fitted or self.contagion_df is None:
            raise RuntimeError("Le moteur doit être entraîné via .fit(...) avant analyze_asset().")

        item = build_asset_features(
            price=price,
            vix=vix,
            window_l=self.window_l,
            horizon_weeks=self.horizon_weeks,
            vol_quantile=self.vol_quantile,
            split_date=self.split_date,
            require_future_target=False,
        )
        if item is None:
            raise ValueError(f"Données insuffisantes pour {ticker}.")

        last_win = item["windows"][-1:]
        last_a1 = item["x_a1"][-1:]
        last_date = item["dates"][-1]
        last_ct = self.contagion_df.reindex([last_date]).ffill().fillna(0.0).to_numpy(dtype=np.float32)

        mean_lat, norm_med = encode_ensemble(self.encoders, last_win, self.device)
        x_a1_ct = np.concatenate([last_a1, last_ct], axis=1)
        x_a4 = np.concatenate([last_a1, mean_lat], axis=1)

        p_a1_ct = float(self.clf_a1_ct.predict_proba(self.scaler_a1_ct.transform(x_a1_ct))[0, 1])
        p_a4 = float(self.clf_a4.predict_proba(self.scaler_a4.transform(x_a4))[0, 1])
        prob_stress = (1.0 - self.blend_weight_a4) * p_a1_ct + self.blend_weight_a4 * p_a4
        lat_norm = float(norm_med[0])

        initial_stress = calibrate_initial_stress(prob_stress, lat_norm, self.ref_latent_norm)
        scenarios = run_whatif_scenarios(
            initial_stress=initial_stress,
            horizon_weeks=whatif_horizon,
            n_paths=n_paths,
        )

        return {
            "ticker": ticker,
            "date": str(last_date.date()),
            "prob_stress": prob_stress,
            "prob_a1_ct": p_a1_ct,
            "prob_a4": p_a4,
            "latent_norm": lat_norm,
            "initial_stress": initial_stress,
            "scenarios": scenarios,
        }

    def analyze_panel(
        self,
        panel: pd.DataFrame,
        vix: pd.Series,
        tickers: List[str],
        whatif_horizon: int = 8,
        n_paths: int = 300,
        export_dir: Optional[Path] = None,
        report_name: str = "panel_risk_report_blend",
    ) -> pd.DataFrame:
        """Analyse un ensemble d'actifs, les classe par P(stress) et exporte CSV/JSON."""
        rows = []
        json_items = []

        for ticker in tickers:
            if ticker not in panel.columns:
                continue
            try:
                r = self.analyze_asset(
                    price=panel[ticker],
                    vix=vix,
                    ticker=ticker,
                    whatif_horizon=whatif_horizon,
                    n_paths=n_paths,
                )
            except ValueError:
                continue

            sc_summary = {
                name: {
                    "p10_final": round(float(val["p10"][-1]), 4),
                    "p50_final": round(float(val["p50"][-1]), 4),
                    "p90_final": round(float(val["p90"][-1]), 4),
                }
                for name, val in r["scenarios"].items()
            }

            rows.append({
                "ticker": r["ticker"],
                "date": r["date"],
                "prob_stress": round(float(r["prob_stress"]), 4),
                "prob_a1_ct": round(float(r["prob_a1_ct"]), 4),
                "prob_a4": round(float(r["prob_a4"]), 4),
                "latent_norm": round(float(r["latent_norm"]), 4),
                "initial_stress": round(float(r["initial_stress"]), 4),
                "calme_p50": sc_summary["Calme"]["p50_final"],
                "choc_modere_p50": sc_summary["Choc modéré"]["p50_final"],
                "contagion_forte_p50": sc_summary["Contagion forte"]["p50_final"],
            })
            json_items.append({
                "ticker": r["ticker"],
                "date": r["date"],
                "prob_stress": round(float(r["prob_stress"]), 4),
                "prob_a1_ct": round(float(r["prob_a1_ct"]), 4),
                "prob_a4": round(float(r["prob_a4"]), 4),
                "latent_norm": round(float(r["latent_norm"]), 4),
                "initial_stress": round(float(r["initial_stress"]), 4),
                "scenarios": sc_summary,
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("prob_stress", ascending=False).reset_index(drop=True)

        if export_dir is not None:
            export_dir = Path(export_dir)
            export_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(export_dir / f"{report_name}.csv", index=False)
            with open(export_dir / f"{report_name}.json", "w", encoding="utf-8") as f:
                json.dump(json_items, f, indent=2, ensure_ascii=False)

        return df
