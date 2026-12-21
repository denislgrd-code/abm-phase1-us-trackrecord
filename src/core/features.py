from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def build_asset_features(
    price: pd.Series,
    vix: pd.Series,
    window_l: int = 32,
    horizon_weeks: int = 4,
    vol_quantile: float = 0.80,
    split_date: str = "2015-01-01",
    require_future_target: bool = True,
) -> Optional[Dict[str, object]]:
    """Construit les fenêtres JEPA, les features A1 (Raw + VIX) et la cible future pour un actif."""
    s = price.dropna()
    min_len = window_l + horizon_weeks + 104
    if len(s) < min_len:
        return None

    tr_mask = np.asarray(s.index < split_date)
    if tr_mask.sum() < 52:
        return None

    ret_1w = s.pct_change(1).fillna(0.0)
    ret_next = ret_1w.shift(-1).fillna(0.0)
    ret_12w = s.pct_change(12).fillna(0.0)
    dd = (s / s.cummax()) - 1.0
    vol_4w = ret_1w.rolling(4, min_periods=2).std().fillna(0.0)
    vol_12w = ret_1w.rolling(12, min_periods=4).std().fillna(0.0)

    # Cible future : volatilité réalisée sur t+1 .. t+horizon_weeks
    r_arr = ret_1w.to_numpy(dtype=np.float32)
    T = len(s)
    fut_vol = np.zeros(T, dtype=np.float32)
    for t in range(T - horizon_weeks):
        fut_vol[t] = float(np.std(r_arr[t + 1 : t + 1 + horizon_weeks]))

    thresh = float(np.quantile(fut_vol[tr_mask], vol_quantile))
    y_future = (fut_vol >= thresh).astype(np.int32)

    # Normalisation strictement causale sur Train uniquement
    ch0_raw = ret_12w.to_numpy(dtype=np.float32)
    ch0 = (ch0_raw - float(ch0_raw[tr_mask].mean())) / max(float(ch0_raw[tr_mask].std()), 0.05)

    vol_arr = vol_12w.to_numpy(dtype=np.float32)
    vol_exc = np.maximum(0.0, vol_arr - float(np.median(vol_arr[tr_mask])))
    ch1 = vol_exc / max(float(vol_exc[tr_mask].std()), 0.01)
    obs = np.stack([ch0, ch1], axis=0)

    end_idx = T - horizon_weeks if require_future_target else T
    valid_idx = np.arange(window_l, end_idx)
    if len(valid_idx) == 0:
        return None

    windows = np.stack([obs[:, t - window_l : t] for t in valid_idx], axis=0)
    v_dates = s.index[valid_idx]
    vix_aligned = vix.reindex(v_dates).ffill().fillna(0.0).to_numpy(dtype=np.float32)

    x_a1 = np.column_stack([
        vol_4w.iloc[valid_idx].to_numpy(dtype=np.float32),
        vol_12w.iloc[valid_idx].to_numpy(dtype=np.float32),
        ret_12w.iloc[valid_idx].to_numpy(dtype=np.float32),
        dd.iloc[valid_idx].to_numpy(dtype=np.float32),
        vix_aligned,
    ])

    return {
        "dates": v_dates,
        "y": y_future[valid_idx],
        "ret_next": ret_next.iloc[valid_idx].to_numpy(dtype=np.float64),
        "x_a1": x_a1,
        "windows": windows,
        "can_train": valid_idx <= (T - horizon_weeks - 1),
        "vol_thresh": thresh,
    }


def build_panel_dataset(
    panel: pd.DataFrame,
    vix: pd.Series,
    tickers: List[str],
    window_l: int = 32,
    horizon_weeks: int = 4,
    vol_quantile: float = 0.80,
    split_date: str = "2015-01-01",
) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble un panel multi-actifs en tableaux prêts pour l'entraînement et l'évaluation."""
    all_dates, all_y, all_a1, all_win = [], [], [], []
    for ticker in tickers:
        if ticker not in panel.columns:
            continue
        item = build_asset_features(
            price=panel[ticker],
            vix=vix,
            window_l=window_l,
            horizon_weeks=horizon_weeks,
            vol_quantile=vol_quantile,
            split_date=split_date,
            require_future_target=True,
        )
        if item is None:
            continue
        all_dates.append(item["dates"])
        all_y.append(item["y"])
        all_a1.append(item["x_a1"])
        all_win.append(item["windows"])

    return (
        pd.DatetimeIndex(np.concatenate([d.to_numpy() for d in all_dates])),
        np.concatenate(all_y),
        np.vstack(all_a1),
        np.concatenate(all_win, axis=0),
    )
