from ucits_map import enrich_with_ucits
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="abm_phase1 — Cockpit Allocation & Risque",
    page_icon="📡",
    layout="wide",
)

# --- Recherche automatique des fichiers ---
def find_file(candidates: list[Path], glob_name: str):
    return next((p for p in candidates if p.exists()), None) or next(Path(".").rglob(glob_name), None)

HISTORY_CSV = find_file(
    [Path("data/tracking/history_v02.csv"), Path("history_v02.csv")],
    "history_v02.csv",
)
ALLOC_CSV = find_file(
    [Path("data/outputs/target_allocation_latest.csv")],
    "target_allocation_latest.csv",
)
ALLOC_HIST_CSV = find_file(
    [Path("data/tracking/allocation_history.csv")],
    "allocation_history.csv",
)
CURRENT_PTF_CSV = Path("data/tracking/current_portfolio.csv")

st.title("📡 abm_phase1 — Cockpit Allocation & Risque")
st.caption("Pilotage hebdomadaire 11 ETF + Cash (`BLEND_50_50_V0.2_SPREAD`) & Radar de stress")

tab_alloc, tab_radar, tab_whatif = st.tabs([
    "🎯 Allocation & Ordres (11 ETF)",
    "📡 Radar & Stress-Tests",
    "🧪 Simulateur What-If",
])

# ==============================================================================
# ONGLET 1 : ALLOCATION CIBLE & ORDRES DE RÉÉQUILIBRAGE
# ==============================================================================
with tab_alloc:
    if ALLOC_CSV is None or not ALLOC_CSV.exists():
        st.warning("Fichier `target_allocation_latest.csv` introuvable. Lance `python src/portfolio_engine.py`.")
    else:
        alloc = pd.read_csv(ALLOC_CSV)
        alloc["w_base_pct"] = (alloc["w_base_iv"] * 100.0).round(2)
        alloc["w_target_pct"] = (alloc["w_target"] * 100.0).round(2)
        sig_date = str(alloc["date"].iloc[0])
        expo_tot = float(alloc["w_target_pct"].sum())
        cash_tgt = max(0.0, round(100.0 - expo_tot, 2))

        c_cap, c_db, c_dt, c_exp = st.columns([2, 2, 2, 2])
        capital = c_cap.number_input("Capital du portefeuille (€)", min_value=500.0, value=10000.0, step=500.0)
        deadband = c_db.number_input("Bande morte (%)", min_value=0.0, max_value=10.0, value=2.5, step=0.5)
        c_dt.metric("Date du signal", sig_date)
        c_exp.metric("Exposition cible / Cash", f"{expo_tot:.1f} %", f"Cash : {cash_tgt:.1f} %", delta_color="off")

        # Chargement des poids actuels sauvegardés (ou 0% par défaut)
        if CURRENT_PTF_CSV.exists():
            saved = pd.read_csv(CURRENT_PTF_CSV).set_index("ticker")["w_current_pct"].to_dict()
        else:
            saved = {}

        edit_df = pd.DataFrame({
            "ticker": alloc["ticker"],
            "regime": alloc["regime"],
            "prob_stress": alloc["prob_stress"],
            "w_base_pct": alloc["w_base_pct"],
            "w_target_pct": alloc["w_target_pct"],
            "w_current_pct": [float(saved.get(t, 0.0)) for t in alloc["ticker"]],
        })

        st.subheader("1. Saisie de tes positions actuelles (%)")
        st.caption("Modifie la colonne `Actuel (%)` puis clique sur sauvegarder pour conserver ton portefeuille d'une semaine à l'autre.")

        edited_ptf = st.data_editor(
            edit_df,
            column_config={
                "ticker": st.column_config.TextColumn("ETF", disabled=True),
                "regime": st.column_config.TextColumn("Régime", disabled=True),
                "prob_stress": st.column_config.NumberColumn("p_Blend", format="%.3f", disabled=True),
                "w_base_pct": st.column_config.NumberColumn("Base IV (%)", format="%.1f", disabled=True),
                "w_target_pct": st.column_config.NumberColumn("Cible (%)", format="%.1f", disabled=True),
                "w_current_pct": st.column_config.NumberColumn("Actuel (%)", min_value=0.0, max_value=100.0, step=0.5, format="%.1f"),
            },
            hide_index=True,
            width="stretch",
            num_rows="fixed",
            key="alloc_editor",
        )

        b1, b2, _ = st.columns([2, 2, 4])
        if b1.button("💾 Sauvegarder mes positions actuelles"):
            CURRENT_PTF_CSV.parent.mkdir(parents=True, exist_ok=True)
            edited_ptf[["ticker", "w_current_pct"]].to_csv(CURRENT_PTF_CSV, index=False)
            st.success(f"Positions sauvegardées dans `{CURRENT_PTF_CSV}`.")
        if b2.button("✅ Aligner mes positions sur la cible"):
            CURRENT_PTF_CSV.parent.mkdir(parents=True, exist_ok=True)
            snap = edited_ptf[["ticker", "w_target_pct"]].rename(columns={"w_target_pct": "w_current_pct"})
            snap.to_csv(CURRENT_PTF_CSV, index=False)
            st.success("Positions alignées sur la cible. Recharge la page (R) pour actualiser le tableau.")

        # Calcul des ordres filtrés par la bande morte
        orders = edited_ptf.copy()
        orders["delta_pct"] = (orders["w_target_pct"] - orders["w_current_pct"]).round(2)

        def decide(d):
            if d >= deadband:
                return "🟢 ACHETER"
            if d <= -deadband:
                return "🔴 VENDRE"
            return "⚪ CONSERVER"

        orders["action"] = orders["delta_pct"].apply(decide)
        orders["montant_eur"] = orders.apply(
            lambda r: round(capital * r["delta_pct"] / 100.0, 2) if abs(r["delta_pct"]) >= deadband else 0.0,
            axis=1,
        )
        orders["cible_eur"] = (capital * orders["w_target_pct"] / 100.0).round(2)

        n_trades = int((orders["action"] != "⚪ CONSERVER").sum())
        cash_curr = max(0.0, round(100.0 - float(orders["w_current_pct"].sum()), 2))
        st.subheader(f"2. Feuille d'ordres — {n_trades} mouvement(s) hors bande morte ({deadband:.1f} %)")
        st.caption(f"Cash actuel estimé : **{cash_curr:.1f} %** ({capital * cash_curr / 100.0:,.0f} €) → Cash cible : **{cash_tgt:.1f} %** ({capital * cash_tgt / 100.0:,.0f} €)")

        st.dataframe(
            enrich_with_ucits(orders, "ticker")[["ticker", "ticker_eu", "isin", "regime", "w_current_pct", "w_target_pct", "delta_pct", "action", "montant_eur", "cible_eur"]]
            .rename(columns={
                "ticker": "Signal", "ticker_eu": "Ticker EU", "isin": "ISIN UCITS",
                "regime": "Régime",
                "w_current_pct": "Actuel (%)",
                "w_target_pct": "Cible (%)",
                "delta_pct": "Écart (%)",
                "action": "Ordre",
                "montant_eur": "Ordre (€)",
                "cible_eur": "Cible (€)",
            }),
            hide_index=True,
            width="stretch",
        )

        # Graphique comparatif Base IV vs Cible BLEND vs Actuel
        ord_plot = orders.sort_values("w_target_pct", ascending=True)
        fig_al = go.Figure()
        fig_al.add_trace(go.Bar(name="Base IV (%)", y=ord_plot["ticker"], x=ord_plot["w_base_pct"], orientation="h", marker_color="#636efa", opacity=0.45))
        fig_al.add_trace(go.Bar(name="Cible BLEND (%)", y=ord_plot["ticker"], x=ord_plot["w_target_pct"], orientation="h", marker_color="#00cc96"))
        fig_al.add_trace(go.Bar(name="Actuel (%)", y=ord_plot["ticker"], x=ord_plot["w_current_pct"], orientation="h", marker_color="#ffa15a"))
        fig_al.update_layout(
            barmode="group",
            title=f"Allocation 11 ETF — Base Inverse-Vol vs Cible BLEND vs Actuel ({sig_date})",
            xaxis_title="Poids (%)",
            height=460,
            margin=dict(l=20, r=20, t=45, b=20),
            template="plotly_dark",
            legend=dict(orientation="h", y=1.10),
        )
        st.plotly_chart(fig_al, width="stretch")

        if ALLOC_HIST_CSV is not None and ALLOC_HIST_CSV.exists():
            ah = pd.read_csv(ALLOC_HIST_CSV)
            ah["date"] = pd.to_datetime(ah["date"], errors="coerce")
            if ah["date"].nunique() > 1:
                st.subheader("Historique de l'exposition totale (%)")
                exp_ts = ah.groupby("date", as_index=False)["w_target"].sum()
                exp_ts["expo_pct"] = exp_ts["w_target"] * 100.0
                fig_exp = go.Figure(go.Scatter(x=exp_ts["date"], y=exp_ts["expo_pct"], mode="lines+markers"))
                fig_exp.update_layout(height=260, template="plotly_dark", yaxis=dict(range=[0, 105], title="Exposition (%)"))
                st.plotly_chart(fig_exp, width="stretch")


# ==============================================================================
# CHARGEMENT HISTORY_V02 POUR ONGLETS 2 ET 3
# ==============================================================================
if HISTORY_CSV is None:
    with tab_radar:
        st.error("Impossible de trouver `history_v02.csv`.")
    st.stop()

df = pd.read_csv(HISTORY_CSV)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"]).reset_index(drop=True)

with st.sidebar:
    st.header("Filtres Radar")
    versions = sorted(df["model_version"].dropna().unique().tolist())
    default_idx = versions.index("BLEND_50_50_V0.2_SPREAD") if "BLEND_50_50_V0.2_SPREAD" in versions else 0
    selected_version = st.selectbox("Version du modèle", versions, index=default_idx)

    dates = sorted(df["date"].dt.date.unique().tolist(), reverse=True)
    selected_date = st.selectbox("Date de relevé", dates, index=0)

    st.divider()
    st.caption(f"Radar : `{HISTORY_CSV}` ({len(dates)} date(s))")
    if ALLOC_CSV is not None:
        st.caption(f"Allocation : `{ALLOC_CSV}`")

df_v = df[df["model_version"] == selected_version].copy()
df_snap = (
    df_v[df_v["date"].dt.date == selected_date]
    .sort_values("prob_stress", ascending=True)
    .reset_index(drop=True)
)

# ==============================================================================
# ONGLET 2 : RADAR & STRESS-TESTS
# ==============================================================================
with tab_radar:
    if df_snap.empty:
        st.warning("Aucune donnée pour cette combinaison date / version.")
    else:
        mean_stress = float(df_snap["prob_stress"].mean())
        max_row = df_snap.iloc[-1]
        n_high = int((df_snap["prob_stress"] >= 0.60).sum())
        n_watch = int(((df_snap["prob_stress"] >= 0.35) & (df_snap["prob_stress"] < 0.60)).sum())
        regime = "CALME" if mean_stress < 0.35 else ("VIGILANCE" if mean_stress < 0.60 else "STRESS ÉLEVÉ")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Régime global", regime)
        k2.metric("Stress moyen", f"{mean_stress:.3f}")
        k3.metric("Actif le plus exposé", f"{max_row['ticker']} ({max_row['prob_stress']:.3f})")
        k4.metric("Alertes actives", f"{n_high} Stress · {n_watch} Vigil.")

        c1, c2 = st.columns([3, 2])
        with c1:
            colors = [
                "#d62728" if v >= 0.60 else "#ff7f0e" if v >= 0.35 else "#2ca02c"
                for v in df_snap["prob_stress"]
            ]
            fig_bar = go.Figure(
                go.Bar(
                    x=df_snap["prob_stress"],
                    y=df_snap["ticker"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:.3f}" for v in df_snap["prob_stress"]],
                    textposition="outside",
                )
            )
            fig_bar.add_vline(x=0.35, line_dash="dash", line_color="orange", opacity=0.7)
            fig_bar.add_vline(x=0.60, line_dash="dash", line_color="red", opacity=0.7)
            fig_bar.update_layout(
                title=f"Probabilité de stress par actif — {selected_version} ({selected_date})",
                xaxis=dict(title="prob_stress", range=[0, 1.05]),
                height=max(380, 28 * len(df_snap)),
                margin=dict(l=20, r=40, t=50, b=30),
                template="plotly_dark",
            )
            st.plotly_chart(fig_bar, width="stretch")

        with c2:
            if df_snap["prob_a1_ct"].notna().any() and df_snap["prob_a4"].notna().any():
                fig_comp = go.Figure()
                fig_comp.add_trace(
                    go.Scatter(
                        x=df_snap["prob_a1_ct"],
                        y=df_snap["prob_a4"],
                        mode="markers+text",
                        text=df_snap["ticker"],
                        textposition="top center",
                        marker=dict(size=10, color=df_snap["prob_stress"], colorscale="RdYlGn_r", cmin=0.0, cmax=1.0),
                    )
                )
                fig_comp.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color="gray"))
                fig_comp.update_layout(
                    title="Décomposition : A1_CT (Contagion) vs A4 (Structurel)",
                    xaxis=dict(title="prob_a1_ct", range=[0, 1.0]),
                    yaxis=dict(title="prob_a4", range=[0, 1.0]),
                    height=max(380, 28 * len(df_snap)),
                    margin=dict(l=20, r=20, t=50, b=30),
                    template="plotly_dark",
                )
                st.plotly_chart(fig_comp, width="stretch")

        st.subheader("Impact estimé par scénario de choc (p50)")
        df_sc = df_snap.sort_values("contagion_forte_p50", ascending=False)
        fig_sc = go.Figure()
        fig_sc.add_trace(go.Bar(name="Calme (p50)", x=df_sc["ticker"], y=df_sc["calme_p50"], marker_color="#2ca02c"))
        fig_sc.add_trace(go.Bar(name="Choc modéré (p50)", x=df_sc["ticker"], y=df_sc["choc_modere_p50"], marker_color="#ff7f0e"))
        fig_sc.add_trace(go.Bar(name="Contagion forte (p50)", x=df_sc["ticker"], y=df_sc["contagion_forte_p50"], marker_color="#d62728"))
        fig_sc.update_layout(
            barmode="group",
            yaxis_title="Amplitude de choc (p50)",
            height=330,
            margin=dict(l=20, r=20, t=20, b=20),
            template="plotly_dark",
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_sc, width="stretch")

        if df_v["date"].nunique() > 1:
            st.subheader("Évolution hebdomadaire du stress moyen")
            ts = df_v.groupby("date", as_index=False)["prob_stress"].mean().sort_values("date")
            fig_ts = go.Figure(go.Scatter(x=ts["date"], y=ts["prob_stress"], mode="lines+markers"))
            fig_ts.update_layout(height=260, template="plotly_dark", yaxis=dict(range=[0, 1]))
            st.plotly_chart(fig_ts, width="stretch")

        with st.expander("Voir les données brutes (`history_v02.csv`)"):
            st.dataframe(df_snap.sort_values("prob_stress", ascending=False), width="stretch")

# ==============================================================================
# ONGLET 3 : SIMULATEUR WHAT-IF
# ==============================================================================
with tab_whatif:
    if not df_snap.empty:
        st.subheader("Simulateur What-If — Portefeuille sur mesure")
        tickers_avail = df_snap["ticker"].tolist()
        default_weights = {t: (20.0 if i < 5 else 0.0) for i, t in enumerate(tickers_avail)}
        w_df = pd.DataFrame({"ticker": tickers_avail, "poids_pct": [default_weights[t] for t in tickers_avail]})

        edited = st.data_editor(
            w_df,
            column_config={
                "ticker": st.column_config.TextColumn("Actif", disabled=True),
                "poids_pct": st.column_config.NumberColumn("Poids (%)", min_value=0.0, max_value=100.0, step=1.0),
            },
            hide_index=True,
            width="stretch",
            num_rows="fixed",
            key="whatif_editor",
        )

        total_w = float(edited["poids_pct"].sum())
        if total_w > 0:
            merged = df_snap.merge(edited, on="ticker", how="inner")
            merged["w"] = merged["poids_pct"] / total_w
            ptf_stress = float((merged["w"] * merged["prob_stress"]).sum())
            ptf_calme = float((merged["w"] * merged["calme_p50"]).sum())
            ptf_mod = float((merged["w"] * merged["choc_modere_p50"]).sum())
            ptf_cont = float((merged["w"] * merged["contagion_forte_p50"]).sum())
            amp = ptf_cont / ptf_calme if ptf_calme > 0 else 0.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total saisi", f"{total_w:.1f} %")
            m2.metric("Stress moyen pondéré", f"{ptf_stress:.3f}")
            m3.metric("Choc modéré (p50)", f"{ptf_mod:.3f}")
            m4.metric("Contagion forte (p50)", f"{ptf_cont:.3f}", f"x{amp:.1f} vs calme", delta_color="inverse")


