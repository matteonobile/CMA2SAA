#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 12 08:30:01 2025

@author: matteo
"""

import streamlit as st
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict
import warnings

# Set seaborn style
sns.set_style("whitegrid")
sns.set_palette("husl")

# ============================================================================
# CORE ALLOCATION ENGINE (Same as before)
# ============================================================================

class ImprovedPortfolioAllocator:
    """Portfolio allocator with independent variance penalties."""
    
    def __init__(self, cov_matrix: pd.DataFrame, benchmark_weights: pd.Series, 
                 risk_aversion: float = 2.5, tracking_penalty: float = 10.0):
        self.assets = cov_matrix.index
        self.cov = cov_matrix.values
        self.bench = benchmark_weights.reindex(self.assets).fillna(0.0).values
        self.gamma = risk_aversion
        self.tracking_penalty = tracking_penalty
        self.asset_variances = np.diag(self.cov)
        self._validate_inputs()
        
    def _validate_inputs(self):
        eigvals = np.linalg.eigvals(self.cov)
        if np.any(eigvals <= 0):
            warnings.warn("Covariance matrix is not positive definite. Adding regularization.")
            self.cov += np.eye(len(self.cov)) * 1e-8
            self.asset_variances = np.diag(self.cov)
        if not np.isclose(self.bench.sum(), 1.0, atol=1e-6):
            raise ValueError(f"Benchmark weights sum to {self.bench.sum()}, not 1.0")
        if np.any(~np.isfinite(self.cov)):
            raise ValueError("Covariance matrix contains NaN or Inf values")

    def _optimize_shadow(self, mu_vec: np.ndarray, bounds_multiplier: float = 3.0) -> Tuple[np.ndarray, Dict]:
        def objective(w):
            port_ret = np.dot(w, mu_vec)
            port_risk = np.dot(w.T, np.dot(self.cov, w))
            active_w = w - self.bench
            independent_penalty = np.sum((active_w ** 2) * self.asset_variances)
            return -(port_ret - 0.5 * self.gamma * port_risk - 0.5 * self.tracking_penalty * independent_penalty)
        
        bounds = tuple((max(-0.30, bench_i - 0.40), min(0.60, bench_i * bounds_multiplier)) 
                      for bench_i in self.bench)
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
        
        result = minimize(objective, x0=self.bench, method='SLSQP', bounds=bounds, 
                         constraints=constraints, options={'maxiter': 500, 'ftol': 1e-9})
        
        if not result.success:
            raise RuntimeError(f"Shadow optimization failed: {result.message}")
        
        w = result.x
        active = w - self.bench
        
        diagnostics = {
            'expected_return': np.dot(w, mu_vec),
            'portfolio_vol': np.sqrt(np.dot(w.T, np.dot(self.cov, w))),
            'tracking_error_full': np.sqrt(np.dot(active.T, np.dot(self.cov, active))),
            'tracking_error_independent': np.sqrt(np.sum((active ** 2) * self.asset_variances)),
            'sum_weights': w.sum(),
            'gross_exposure': np.abs(w).sum(),
            'num_shorts': np.sum(w < -1e-6),
        }
        return w, diagnostics

    def _project_to_feasible(self, target_weights: np.ndarray, mu_posterior: np.ndarray,
                            return_preservation_weight: float = 50.0) -> Tuple[np.ndarray, Dict]:
        target_return = np.dot(target_weights, mu_posterior)
        
        def objective(w):
            diff = w - target_weights
            te_var = np.dot(diff.T, np.dot(self.cov, diff))
            proj_return = np.dot(w, mu_posterior)
            return_loss = (target_return - proj_return) ** 2
            return te_var + return_preservation_weight * return_loss
        
        bounds = tuple((0.0, 1.0) for _ in self.assets)
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
        
        positive_weights = np.maximum(target_weights, 0)
        x0 = positive_weights / positive_weights.sum() if positive_weights.sum() > 0 else self.bench
        
        result = minimize(objective, x0=x0, method='SLSQP', bounds=bounds, 
                         constraints=constraints, options={'maxiter': 500, 'ftol': 1e-9})
        
        w = result.x
        diff = w - target_weights
        
        diagnostics = {
            'target_return': target_return,
            'achieved_return': np.dot(w, mu_posterior),
            'return_loss_bps': 10000 * (target_return - np.dot(w, mu_posterior)),
            'te_vs_pure_view': np.sqrt(np.dot(diff.T, np.dot(self.cov, diff))),
            'te_vs_benchmark': np.sqrt(np.dot((w - self.bench).T, np.dot(self.cov, w - self.bench))),
        }
        return w, diagnostics

    def allocate(self, mu_prior: pd.Series, mu_posterior: pd.Series, 
                bounds_multiplier: float = 3.0, return_preservation_weight: float = 50.0):
        w_prior_shadow, diag_prior = self._optimize_shadow(mu_prior.values, bounds_multiplier)
        w_post_shadow, diag_post = self._optimize_shadow(mu_posterior.values, bounds_multiplier)
        delta = w_post_shadow - w_prior_shadow
        w_pure_view = self.bench + delta
        w_final, diag_proj = self._project_to_feasible(w_pure_view, mu_posterior.values, return_preservation_weight)
        
        results_df = pd.DataFrame({
            'Benchmark': self.bench,
            'Shadow_Prior': w_prior_shadow,
            'Shadow_Posterior': w_post_shadow,
            'Delta': delta,
            'Pure_View': w_pure_view,
            'Final_Allocation': w_final,
            'Active_vs_Bench': w_final - self.bench,
        }, index=self.assets)
        
        all_diagnostics = {
            'shadow_prior': diag_prior,
            'shadow_posterior': diag_post,
            'projection': diag_proj,
            'view_strength': np.linalg.norm(delta),
        }
        
        return results_df, all_diagnostics


# ============================================================================
# CALIBRATION UTILITIES
# ============================================================================

def compute_vif_scores(cov_matrix: pd.DataFrame) -> pd.Series:
    """
    Compute Variance Inflation Factor for each asset.
    VIF = 1 / (1 - R²) where R² is from regressing asset on all others.
    """
    corr_matrix = cov_matrix / np.sqrt(np.outer(np.diag(cov_matrix), np.diag(cov_matrix)))
    vifs = {}
    
    for i, asset in enumerate(cov_matrix.index):
        # R² = correlation of asset with its prediction from others
        # For simplicity, use the maximum absolute correlation with other assets
        other_corrs = np.abs(corr_matrix.iloc[i, :].drop(asset))
        max_corr = other_corrs.max() if len(other_corrs) > 0 else 0
        r_squared = max_corr ** 2
        vif = 1 / (1 - r_squared) if r_squared < 0.99 else 100
        vifs[asset] = vif
    
    return pd.Series(vifs)


def suggest_tracking_penalty(cov_matrix: pd.DataFrame, benchmark: pd.Series, 
                             base_penalty: float = 10.0, target_vif: float = 5.0) -> Tuple[float, pd.Series]:
    """
    Suggest tracking penalty based on VIF analysis.
    Higher collinearity → Higher penalty needed.
    """
    vifs = compute_vif_scores(cov_matrix)
    max_vif = vifs.max()
    
    # Scale penalty by VIF
    suggested_penalty = base_penalty * (max_vif / target_vif)
    
    return suggested_penalty, vifs


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_allocation_comparison(results_df, assets):
    """Bar chart comparing benchmark vs final allocation."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(assets))
    width = 0.35
    
    ax.bar(x - width/2, results_df['Benchmark'] * 100, width, label='Benchmark', alpha=0.8)
    ax.bar(x + width/2, results_df['Final_Allocation'] * 100, width, label='Final Allocation', alpha=0.8)
    
    ax.set_xlabel('Asset', fontsize=12)
    ax.set_ylabel('Weight (%)', fontsize=12)
    ax.set_title('Benchmark vs Final Allocation', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(assets, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_portfolio_evolution(results_df, assets):
    """Line chart showing portfolio weight evolution."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    stages = ['Benchmark', 'Shadow_Prior', 'Shadow_Posterior', 'Pure_View', 'Final_Allocation']
    stage_labels = ['Benchmark', 'Shadow Prior', 'Shadow Post', 'Pure View', 'Final']
    
    for asset in assets:
        weights = [results_df.loc[asset, stage] * 100 for stage in stages]
        ax.plot(stage_labels, weights, marker='o', linewidth=2, markersize=8, label=asset)
    
    ax.set_xlabel('Stage', fontsize=12)
    ax.set_ylabel('Weight (%)', fontsize=12)
    ax.set_title('Portfolio Weight Evolution', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_tracking_error_comparison(diagnostics):
    """Bar chart showing tracking error breakdown."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    metrics = [
        'Shadow TE\n(Full Cov)',
        'Shadow TE\n(Independent)',
        'Final TE vs\nBenchmark'
    ]
    values = [
        diagnostics['shadow_posterior']['tracking_error_full'] * 100,
        diagnostics['shadow_posterior']['tracking_error_independent'] * 100,
        diagnostics['projection']['te_vs_benchmark'] * 100
    ]
    
    colors = sns.color_palette("Reds_r", n_colors=3)
    bars = ax.bar(metrics, values, color=colors, alpha=0.8)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    ax.set_ylabel('Tracking Error (%)', fontsize=12)
    ax.set_title('Tracking Error Breakdown', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_active_weights(results_df, assets):
    """Horizontal bar chart of active weights vs benchmark."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    active = results_df['Active_vs_Bench'] * 100
    colors = ['green' if x > 0 else 'red' for x in active]
    
    ax.barh(assets, active, color=colors, alpha=0.7)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    
    ax.set_xlabel('Active Weight (%)', fontsize=12)
    ax.set_title('Active Weights vs Benchmark', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    return fig


# ============================================================================
# STREAMLIT APPLICATION
# ============================================================================

def main():
    st.set_page_config(page_title="Portfolio Allocation Tool", layout="wide", 
                      page_icon="📊")
    
    st.title("🎯 Strategic Portfolio Allocation Tool")
    st.markdown("### Translate CIO Views into Investable Portfolios")
    st.markdown("---")
    
    # ========================================================================
    # SIDEBAR: Data Input
    # ========================================================================
    
    with st.sidebar:
        st.header("📥 Portfolio Setup")
        
        # Example data or custom input
        use_example = st.checkbox("Use Example Data", value=True)
        
        if use_example:
            assets = ['US_Large_Cap', 'US_Small_Cap', 'Intl_Developed', 'Emerging_Mkts', 'US_Bonds']
            
            # Covariance matrix (example)
            vols = np.array([0.18, 0.24, 0.20, 0.28, 0.05])
            corr = np.array([
                [1.00, 0.85, 0.75, 0.65, -0.10],
                [0.85, 1.00, 0.70, 0.70, -0.15],
                [0.75, 0.70, 1.00, 0.80, -0.05],
                [0.65, 0.70, 0.80, 1.00, -0.20],
                [-0.10, -0.15, -0.05, -0.20, 1.00]
            ])
            cov = pd.DataFrame(np.outer(vols, vols) * corr, index=assets, columns=assets)
            
            # Benchmark
            bench = pd.Series([0.30, 0.10, 0.20, 0.05, 0.35], index=assets)
            
            # Prior returns
            mu_prior = pd.Series([0.08, 0.09, 0.07, 0.10, 0.03], index=assets)
            
            st.success("✅ Example data loaded")
            
        else:
            st.info("Custom data input not yet implemented. Use example for now.")
            assets = []
            cov = pd.DataFrame()
            bench = pd.Series()
            mu_prior = pd.Series()
        
        if len(assets) == 0:
            st.stop()
        
        st.markdown("---")
        st.header("🎨 CIO View Editor")
        
        # View editor
        st.markdown("**Adjust Expected Returns:**")
        mu_post_dict = {}
        for asset in assets:
            mu_post_dict[asset] = st.number_input(
                f"{asset}", 
                min_value=-0.10, 
                max_value=0.30, 
                value=float(mu_prior[asset]),
                step=0.005,
                format="%.3f",
                key=f"return_{asset}"
            )
        
        mu_posterior = pd.Series(mu_post_dict)
        
        # Show what changed
        view_diff = mu_posterior - mu_prior
        st.markdown("**View Changes:**")
        changes_exist = False
        for asset in assets:
            diff = view_diff[asset]
            if abs(diff) > 0.001:
                changes_exist = True
                color = "green" if diff > 0 else "red"
                st.markdown(f":{color}[{asset}: {diff:+.1%}]")
        
        if not changes_exist:
            st.info("No views applied yet")
    
    # ========================================================================
    # MAIN AREA: Calibration and Results
    # ========================================================================
    
    # Compute suggested penalty
    suggested_penalty, vifs = suggest_tracking_penalty(cov, bench)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🔧 Calibration: Tracking Penalty")
        
        st.markdown("""
        The **tracking penalty** controls how aggressively shadow portfolios deviate from the benchmark.
        - **Higher penalty** → Conservative, stays close to benchmark
        - **Lower penalty** → Aggressive, fully expresses views
        """)
        
        # VIF Analysis
        with st.expander("📊 Collinearity Analysis (VIF)", expanded=False):
            st.markdown("**Variance Inflation Factors:**")
            vif_df = pd.DataFrame({
                'Asset': vifs.index,
                'VIF': vifs.values,
                'Interpretation': ['Severe' if v > 10 else 'Moderate' if v > 5 else 'Low' for v in vifs.values]
            })
            st.dataframe(vif_df, hide_index=True, use_container_width=True)
            
            max_vif = vifs.max()
            if max_vif > 10:
                st.warning(f"⚠️ High collinearity detected (max VIF: {max_vif:.1f}). Higher penalty recommended.")
            else:
                st.info(f"✓ Moderate collinearity (max VIF: {max_vif:.1f})")
        
        # Penalty slider
        st.markdown(f"**Suggested Penalty:** `{suggested_penalty:.1f}` (based on VIF analysis)")
        
        tracking_penalty = st.slider(
            "Adjust Tracking Penalty",
            min_value=1.0,
            max_value=50.0,
            value=float(suggested_penalty),
            step=0.5,
            help="Higher values keep shadow portfolios closer to benchmark"
        )
        
        penalty_ratio = tracking_penalty / suggested_penalty
        if penalty_ratio > 1.5:
            st.info("🛡️ Conservative setting - shadow portfolios will stay close to benchmark")
        elif penalty_ratio < 0.7:
            st.warning("🚀 Aggressive setting - shadow portfolios will deviate significantly")
        else:
            st.success("✓ Balanced setting near suggested value")
    
    with col2:
        st.subheader("⚙️ Advanced Options")
        
        risk_aversion = st.slider("Risk Aversion", 1.0, 5.0, 2.5, 0.1)
        bounds_multiplier = st.slider("Shadow Bounds Multiplier", 1.5, 5.0, 3.0, 0.5,
                                     help="How much can shadow portfolios deviate from benchmark")
        return_preservation = st.slider("Return Preservation Weight", 10.0, 100.0, 50.0, 5.0,
                                       help="How hard to try preserving returns in projection step")
    
    # ========================================================================
    # RUN ALLOCATION
    # ========================================================================
    
    st.markdown("---")
    
    if st.button("🚀 Run Allocation", type="primary", use_container_width=True):
        with st.spinner("Optimizing portfolios..."):
            try:
                # Create allocator
                allocator = ImprovedPortfolioAllocator(
                    cov, bench, 
                    risk_aversion=risk_aversion,
                    tracking_penalty=tracking_penalty
                )
                
                # Run allocation
                results_df, diagnostics = allocator.allocate(
                    mu_prior, mu_posterior,
                    bounds_multiplier=bounds_multiplier,
                    return_preservation_weight=return_preservation
                )
                
                # ============================================================
                # RESULTS VISUALIZATION
                # ============================================================
                
                st.success("✅ Allocation Complete!")
                
                tab1, tab2, tab3, tab4 = st.tabs(["📊 Allocation", "🔍 Shadow Portfolios", "📈 Analytics", "📋 Diagnostics"])
                
                # TAB 1: Main Allocation Results
                with tab1:
                    st.subheader("Final Portfolio Allocation")
                    
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        # Display table
                        display_df = results_df[['Benchmark', 'Final_Allocation', 'Active_vs_Bench']].copy()
                        display_df.columns = ['Benchmark', 'Final', 'Active']
                        display_df = (display_df * 100).round(2)
                        st.dataframe(display_df.style.format("{:.2f}%"), use_container_width=True)
                        
                        # Active weights chart
                        st.pyplot(plot_active_weights(results_df, assets))
                    
                    with col2:
                        # Comparison chart
                        st.pyplot(plot_allocation_comparison(results_df, assets))
                
                # TAB 2: Shadow Portfolios
                with tab2:
                    st.subheader("Shadow Portfolio Evolution")
                    
                    # Line chart showing progression
                    st.pyplot(plot_portfolio_evolution(results_df, assets))
                    
                    # Show full table
                    st.markdown("**Detailed Breakdown:**")
                    detailed_df = (results_df * 100).round(2)
                    st.dataframe(detailed_df.style.format("{:.2f}%"), use_container_width=True)
                
                # TAB 3: Analytics
                with tab3:
                    st.subheader("Risk & Return Analytics")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "Shadow Prior Return",
                            f"{diagnostics['shadow_prior']['expected_return']:.2%}"
                        )
                        st.metric(
                            "Shadow Prior Vol",
                            f"{diagnostics['shadow_prior']['portfolio_vol']:.2%}"
                        )
                    
                    with col2:
                        st.metric(
                            "Shadow Posterior Return",
                            f"{diagnostics['shadow_posterior']['expected_return']:.2%}",
                            delta=f"{diagnostics['shadow_posterior']['expected_return'] - diagnostics['shadow_prior']['expected_return']:.2%}"
                        )
                        st.metric(
                            "Shadow Posterior Vol",
                            f"{diagnostics['shadow_posterior']['portfolio_vol']:.2%}"
                        )
                    
                    with col3:
                        st.metric(
                            "Final Return",
                            f"{diagnostics['projection']['achieved_return']:.2%}"
                        )
                        st.metric(
                            "TE vs Benchmark",
                            f"{diagnostics['projection']['te_vs_benchmark']:.2%}"
                        )
                    
                    # Tracking Error Comparison
                    st.markdown("---")
                    st.markdown("**Tracking Error Analysis:**")
                    st.pyplot(plot_tracking_error_comparison(diagnostics))
                    
                    # Additional metrics table
                    st.markdown("**Portfolio Characteristics:**")
                    metrics_df = pd.DataFrame({
                        'Metric': [
                            'View Strength (L2 Norm)',
                            'Shadow Gross Exposure',
                            'Shadow Number of Shorts',
                            'Return Loss (bps)',
                            'TE vs Pure View'
                        ],
                        'Value': [
                            f"{diagnostics['view_strength']:.4f}",
                            f"{diagnostics['shadow_posterior']['gross_exposure']:.2f}",
                            f"{int(diagnostics['shadow_posterior']['num_shorts'])}",
                            f"{diagnostics['projection']['return_loss_bps']:.1f}",
                            f"{diagnostics['projection']['te_vs_pure_view']:.2%}"
                        ]
                    })
                    st.dataframe(metrics_df, hide_index=True, use_container_width=True)
                
                # TAB 4: Full Diagnostics
                with tab4:
                    st.subheader("Complete Diagnostic Output")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Shadow Prior:**")
                        diag_prior_df = pd.DataFrame.from_dict(
                            diagnostics['shadow_prior'], 
                            orient='index', 
                            columns=['Value']
                        )
                        st.dataframe(diag_prior_df)
                    
                    with col2:
                        st.markdown("**Shadow Posterior:**")
                        diag_post_df = pd.DataFrame.from_dict(
                            diagnostics['shadow_posterior'], 
                            orient='index', 
                            columns=['Value']
                        )
                        st.dataframe(diag_post_df)
                    
                    st.markdown("**Projection:**")
                    diag_proj_df = pd.DataFrame.from_dict(
                        diagnostics['projection'], 
                        orient='index', 
                        columns=['Value']
                    )
                    st.dataframe(diag_proj_df)
                
            except Exception as e:
                st.error(f"❌ Optimization failed: {str(e)}")
                st.exception(e)


if __name__ == "__main__":
    main()