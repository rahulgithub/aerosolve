#!/usr/bin/env python3
"""
CDO Simulation — Full Pipeline
================================
End-to-end CDO construction and analysis from a pool of 10,000 loans.

Pipeline:
  1. Generate 10K diversified loan pool
  2. Build Gaussian copula correlated default model
  3. Construct CDO with 6 tranches (AAA through Equity)
  4. Run Monte Carlo waterfall simulation
  5. Price tranches and compute analytics
  6. Generate risk reports and sensitivity analysis

Usage:
    python run_simulation.py [--scenarios 5000] [--horizon 5] [--seed 42]

For educational purposes — Finance class CDO construction exercise.
"""

import argparse
import sys
import time
import numpy as np
import pandas as pd

from loan_generator import generate_loan_pool
from default_model import build_default_model_from_dataframe, GaussianCopulaDefaultModel
from cdo_structure import create_standard_cdo, WaterfallEngine, compute_tranche_analytics, CDO
from cdo_pricing import price_tranches, compute_equity_irr


def run_sensitivity_analysis(
    df: pd.DataFrame,
    pool_notional: float,
    base_scenarios: int = 1000,
    horizon: int = 5,
) -> pd.DataFrame:
    """
    Run sensitivity analysis across different correlation assumptions.
    This demonstrates how CDO tranche losses depend heavily on default correlation —
    a key lesson from the 2008 financial crisis.
    """
    correlations = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
    results = []

    for rho in correlations:
        model = build_default_model_from_dataframe(df, asset_correlation=rho, sector_correlation=rho * 0.5)
        dm, dt = model.simulate_defaults(n_scenarios=base_scenarios, horizon_years=horizon)

        cdo = create_standard_cdo(pool_notional)
        engine = WaterfallEngine(cdo, df)
        sr = engine.run_all_scenarios(dm, dt, n_scenarios=base_scenarios)

        pool_el = sr["pool_loss"].mean()
        row = {"correlation": rho, "pool_el_pct": pool_el / pool_notional * 100}
        for t in cdo.tranches:
            col = f"{t.name}_loss_pct"
            if col in sr.columns:
                row[f"{t.name}_el_pct"] = sr[col].mean()
                row[f"{t.name}_p_loss"] = (sr[f"{t.name}_loss"] > 0).mean() * 100
        results.append(row)

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="CDO Simulation Pipeline")
    parser.add_argument("--scenarios", type=int, default=5000, help="Number of Monte Carlo scenarios")
    parser.add_argument("--horizon", type=int, default=5, help="Simulation horizon in years")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--loans", type=int, default=10000, help="Number of loans in pool")
    parser.add_argument("--sensitivity", action="store_true", help="Run correlation sensitivity analysis")
    parser.add_argument("--output-dir", type=str, default=".", help="Output directory for CSV files")
    args = parser.parse_args()

    print("=" * 80)
    print("  CDO SIMULATION — COLLATERALIZED DEBT OBLIGATION FROM 10,000 LOANS")
    print("  For Finance Class — Educational Use")
    print("=" * 80)
    print(f"  Scenarios: {args.scenarios} | Horizon: {args.horizon}yr | Seed: {args.seed}")
    print(f"  Loans: {args.loans}")
    print("=" * 80)

    t0 = time.time()

    # =========================================================================
    # STEP 1: Generate Loan Pool
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 1: LOAN POOL GENERATION")
    print("=" * 80)

    df = generate_loan_pool(n_loans=args.loans, seed=args.seed)
    pool_notional = df["principal"].sum()

    print(f"  Total loans:       {len(df):,}")
    print(f"  Pool notional:     ${pool_notional:,.2f}")

    wac = (df["coupon_rate"] * df["principal"]).sum() / pool_notional
    was = (df["spread_bps"] * df["principal"]).sum() / pool_notional
    wapd = (df["default_probability"] * df["principal"]).sum() / pool_notional

    print(f"  Wtd avg coupon:    {wac*100:.3f}%")
    print(f"  Wtd avg spread:    {was:.1f} bps")
    print(f"  Wtd avg PD:        {wapd*100:.4f}%")
    print(f"\n  Loan type mix:")
    for lt, count in df["loan_type"].value_counts().items():
        sub = df[df["loan_type"] == lt]
        print(f"    {lt:<25} {count:>5} loans  ${sub['principal'].sum():>16,.2f}  "
              f"({sub['principal'].sum()/pool_notional*100:.1f}%)")

    print(f"\n  Credit rating distribution:")
    for cr in ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]:
        sub = df[df["credit_rating"] == cr]
        if len(sub) > 0:
            print(f"    {cr:<5} {len(sub):>5} loans  ${sub['principal'].sum():>16,.2f}")

    print(f"\n  Geographic distribution:")
    for region, count in df["geographic_region"].value_counts().items():
        print(f"    {region:<15} {count:>5} loans")

    # =========================================================================
    # STEP 2: CDO Structure
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 2: CDO CAPITAL STRUCTURE")
    print("=" * 80)

    cdo = create_standard_cdo(pool_notional, deal_name="ACME CDO 2024-1")
    cdo.print_structure()

    # =========================================================================
    # STEP 3: Default Simulation
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: CORRELATED DEFAULT SIMULATION (GAUSSIAN COPULA)")
    print("=" * 80)

    model = build_default_model_from_dataframe(
        df, asset_correlation=0.20, sector_correlation=0.10, seed=args.seed
    )

    print(f"  Model: Multi-factor Gaussian Copula")
    print(f"  Asset correlation (rho_market): 0.20")
    print(f"  Sector correlation (rho_sector): 0.10")
    print(f"  Running {args.scenarios:,} Monte Carlo scenarios...")

    default_matrix, default_times = model.simulate_defaults(
        n_scenarios=args.scenarios, horizon_years=args.horizon
    )

    losses = model.compute_portfolio_loss_distribution(df["principal"].values, default_matrix)
    stats = model.loss_statistics(losses, pool_notional)

    print(f"\n  PORTFOLIO LOSS DISTRIBUTION ({args.horizon}-year horizon):")
    print(f"  {'Expected Loss:':<25} ${stats['expected_loss']:>16,.2f} ({stats['expected_loss_pct']:.2f}%)")
    print(f"  {'Std Dev:':<25} ${stats['std_loss']:>16,.2f}")
    print(f"  {'VaR 95%:':<25} ${stats['loss_95th']:>16,.2f} ({stats['var_95_pct']:.2f}%)")
    print(f"  {'VaR 99%:':<25} ${stats['loss_99th']:>16,.2f} ({stats['var_99_pct']:.2f}%)")
    print(f"  {'Expected Shortfall 99%:':<25} ${stats['es_99']:>16,.2f}")
    print(f"  {'Maximum Loss:':<25} ${stats['max_loss']:>16,.2f}")

    default_rates = default_matrix.sum(axis=1) / default_matrix.shape[1]
    print(f"\n  Default rate: mean={default_rates.mean()*100:.2f}%, "
          f"max={default_rates.max()*100:.2f}%, "
          f"std={default_rates.std()*100:.2f}%")

    # =========================================================================
    # STEP 4: Waterfall Simulation
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: CDO WATERFALL SIMULATION")
    print("=" * 80)

    engine = WaterfallEngine(cdo, df)
    print(f"  Running waterfall across {args.scenarios:,} scenarios...")
    scenario_results = engine.run_all_scenarios(
        default_matrix, default_times, n_scenarios=args.scenarios
    )

    # =========================================================================
    # STEP 5: Tranche Analytics
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 5: TRANCHE ANALYTICS")
    print("=" * 80)

    analytics = compute_tranche_analytics(scenario_results, cdo)

    print(f"\n{'Tranche':<10} {'Target':<7} {'Implied':<8} {'EL$':>14} {'EL%':>8} "
          f"{'P(Loss)':>8} {'VaR95%':>8} {'VaR99%':>8} {'CE%':>7}")
    print("-" * 90)
    for _, row in analytics.iterrows():
        print(f"{row['tranche']:<10} {row['target_rating']:<7} {row['implied_rating']:<8} "
              f"${row['expected_loss']:>12,.2f} {row['expected_loss_pct']:>7.4f}% "
              f"{row['prob_of_loss']:>7.2f}% {row['var_95_pct']:>7.3f}% "
              f"{row['var_99_pct']:>7.3f}% {row['credit_enhancement']:>6.2f}%")

    # =========================================================================
    # STEP 6: Pricing
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 6: TRANCHE PRICING")
    print("=" * 80)

    pricing = price_tranches(cdo, scenario_results)

    print(f"\n{'Tranche':<10} {'Rating':<6} {'Notional':>14} {'Spread':>8} "
          f"{'B/E Spd':>8} {'Excess':>8} {'Price':>8}")
    print("-" * 80)
    for _, row in pricing.iterrows():
        spread_str = f"{row['offered_spread_bps']:.0f}bp" if not row['is_equity'] else "Resid"
        print(f"{row['tranche']:<10} {row['rating']:<6} ${row['notional']:>12,.2f} "
              f"{spread_str:>8} {row['breakeven_spread_bps']:>7.1f}bp "
              f"{row['excess_spread_bps']:>7.1f}bp ${row['dollar_price']:>6.2f}")

    # Single scenario IRR for equity
    single_result = engine.run_waterfall(default_matrix, default_times, scenario_idx=0)
    equity_notional = cdo.tranches[-1].notional
    equity_irr = compute_equity_irr(cdo, single_result, equity_notional)
    print(f"\n  Equity IRR (sample scenario): {equity_irr*100:.2f}%")

    # =========================================================================
    # STEP 7: Sensitivity Analysis (optional)
    # =========================================================================
    if args.sensitivity:
        print("\n" + "=" * 80)
        print("STEP 7: CORRELATION SENSITIVITY ANALYSIS")
        print("=" * 80)
        print("  Testing how tranche losses change with default correlation...")
        print("  (This is the key risk the market underestimated in 2007-2008)\n")

        sens = run_sensitivity_analysis(df, pool_notional, base_scenarios=1000, horizon=args.horizon)

        print(f"{'Corr':>6} {'Pool EL%':>9}", end="")
        for t in cdo.tranches:
            print(f" {t.name+' EL%':>12}", end="")
        print()
        print("-" * (6 + 9 + 12 * len(cdo.tranches)))

        for _, row in sens.iterrows():
            print(f"{row['correlation']:>6.2f} {row['pool_el_pct']:>8.3f}%", end="")
            for t in cdo.tranches:
                col = f"{t.name}_el_pct"
                if col in row:
                    print(f" {row[col]:>11.4f}%", end="")
            print()

        print("\n  Key insight: As correlation increases, senior tranches become MORE risky")
        print("  while equity tranches become LESS risky (more diversification in tail).")
        print("  This 'correlation smile' was widely misunderstood before 2008.")

    # =========================================================================
    # Output
    # =========================================================================
    print("\n" + "=" * 80)
    print("OUTPUT FILES")
    print("=" * 80)

    out = args.output_dir
    df.to_csv(f"{out}/loan_pool.csv", index=False)
    scenario_results.to_csv(f"{out}/scenario_results.csv", index=False)
    analytics.to_csv(f"{out}/tranche_analytics.csv", index=False)
    pricing.to_csv(f"{out}/tranche_pricing.csv", index=False)

    print(f"  {out}/loan_pool.csv         — {len(df):,} loans with all attributes")
    print(f"  {out}/scenario_results.csv   — {len(scenario_results):,} scenario outcomes")
    print(f"  {out}/tranche_analytics.csv  — Tranche risk analytics")
    print(f"  {out}/tranche_pricing.csv    — Tranche pricing results")

    elapsed = time.time() - t0
    print(f"\n  Total runtime: {elapsed:.1f} seconds")
    print(f"\n{'='*80}")
    print("  SIMULATION COMPLETE")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
