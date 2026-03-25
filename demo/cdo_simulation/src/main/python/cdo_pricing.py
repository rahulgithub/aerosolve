"""
CDO Tranche Pricing
====================
Prices CDO tranches using:
  1. Actuarial (expected loss) method
  2. Risk-neutral spread pricing
  3. Break-even spread calculation

Also computes WAL (weighted average life), duration, and fair value.

For educational purposes — Finance class CDO construction exercise.
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from cdo_structure import CDO, Tranche, WaterfallEngine


def price_tranches(
    cdo: CDO,
    scenario_results: pd.DataFrame,
    risk_free_rate: float = 0.045,
    market_risk_premium: float = 0.03,
) -> pd.DataFrame:
    """
    Price each tranche and compute fair spread / value.

    Parameters
    ----------
    cdo : CDO
        The CDO structure.
    scenario_results : pd.DataFrame
        Output from WaterfallEngine.run_all_scenarios().
    risk_free_rate : float
        Risk-free discount rate.
    market_risk_premium : float
        Additional risk premium for credit risk.

    Returns
    -------
    pd.DataFrame with pricing results per tranche.
    """
    pricing = []

    for t in cdo.tranches:
        loss_col = f"{t.name}_loss"
        if loss_col not in scenario_results.columns:
            continue

        losses = scenario_results[loss_col].values
        n_scenarios = len(losses)

        # Expected loss
        el = np.mean(losses)
        el_pct = el / t.notional * 100 if t.notional > 0 else 0

        # Probability of any loss
        prob_loss = np.mean(losses > 0)

        # Expected recovery on tranche (for defaulted amount)
        total_loss_if_hit = np.mean(losses[losses > 0]) if prob_loss > 0 else 0

        # Break-even spread: spread at which PV of spread payments = PV of expected losses
        # Simplified: annual spread * WAL = EL / notional
        wal = _estimate_wal(t)

        if wal > 0 and t.notional > 0 and not t.is_equity:
            breakeven_spread_bps = (el / t.notional) / wal * 10000
        else:
            breakeven_spread_bps = 0

        # Fair value calculation
        # PV of coupon payments - PV of expected losses
        if not t.is_equity:
            annual_coupon = t.notional * (t.coupon_spread_bps / 10000)
            pv_coupons = sum(
                annual_coupon / (1 + risk_free_rate) ** yr
                for yr in range(1, int(wal) + 1)
            )
            pv_losses = sum(
                (el / wal) / (1 + risk_free_rate + market_risk_premium) ** yr
                for yr in range(1, int(wal) + 1)
            ) if wal > 0 else 0
            fair_value = t.notional - pv_losses
            dollar_price = fair_value / t.notional * 100 if t.notional > 0 else 0
        else:
            # Equity priced as residual
            mean_equity_return = t.notional - el
            fair_value = mean_equity_return
            dollar_price = fair_value / t.notional * 100 if t.notional > 0 else 0
            breakeven_spread_bps = 0

        # Excess spread: offered spread minus breakeven
        excess_spread_bps = t.coupon_spread_bps - breakeven_spread_bps

        pricing.append({
            "tranche": t.name,
            "rating": t.rating,
            "notional": t.notional,
            "offered_spread_bps": t.coupon_spread_bps,
            "breakeven_spread_bps": round(breakeven_spread_bps, 1),
            "excess_spread_bps": round(excess_spread_bps, 1),
            "expected_loss": el,
            "expected_loss_pct": round(el_pct, 4),
            "prob_of_loss_pct": round(prob_loss * 100, 2),
            "wal_years": wal,
            "fair_value": round(fair_value, 2),
            "dollar_price": round(dollar_price, 4),
            "is_equity": t.is_equity,
        })

    return pd.DataFrame(pricing)


def _estimate_wal(tranche: Tranche) -> float:
    """
    Estimate weighted average life for a tranche.
    Senior tranches have shorter WAL (paid first), equity has longer WAL.
    """
    if tranche.is_equity:
        return 5.0
    base_wal_map = {
        "AAA": 3.5, "AA": 4.0, "A": 4.5,
        "BBB": 5.0, "BB": 5.5, "NR": 5.0,
    }
    return base_wal_map.get(tranche.rating, 5.0)


def compute_equity_irr(
    cdo: CDO,
    waterfall_results: Dict,
    equity_investment: float,
) -> float:
    """
    Compute the internal rate of return (IRR) for the equity tranche.

    Uses the period-by-period cash flows from a single waterfall run.
    """
    periods_df = waterfall_results["periods"]
    equity_tranche = None
    for t in cdo.tranches:
        if t.is_equity:
            equity_tranche = t
            break

    if equity_tranche is None:
        return 0.0

    # Cash flows: initial investment (negative) + periodic payments
    cash_flows = [-equity_investment]
    for _, row in periods_df.iterrows():
        interest = row.get(f"{equity_tranche.name}_interest", 0)
        principal = row.get(f"{equity_tranche.name}_principal", 0)
        cash_flows.append(interest + principal)

    # Newton's method for IRR
    return _irr_newton(cash_flows)


def _irr_newton(cash_flows: List[float], guess: float = 0.10, tol: float = 1e-8, max_iter: int = 100) -> float:
    """Compute IRR using Newton-Raphson method."""
    r = guess
    for _ in range(max_iter):
        npv = sum(cf / (1 + r) ** t for t, cf in enumerate(cash_flows))
        dnpv = sum(-t * cf / (1 + r) ** (t + 1) for t, cf in enumerate(cash_flows))
        if abs(dnpv) < 1e-12:
            break
        r_new = r - npv / dnpv
        if abs(r_new - r) < tol:
            return r_new
        r = r_new
    return r


if __name__ == "__main__":
    from loan_generator import generate_loan_pool
    from default_model import build_default_model_from_dataframe
    from cdo_structure import create_standard_cdo, WaterfallEngine

    print("Generating pool and running simulation for pricing...")
    df = generate_loan_pool(10000)
    pool_notional = df["principal"].sum()

    cdo = create_standard_cdo(pool_notional)
    model = build_default_model_from_dataframe(df)
    default_matrix, default_times = model.simulate_defaults(n_scenarios=2000, horizon_years=5)

    engine = WaterfallEngine(cdo, df)
    scenario_results = engine.run_all_scenarios(default_matrix, default_times, n_scenarios=2000)

    pricing = price_tranches(cdo, scenario_results)

    print(f"\n{'='*90}")
    print("CDO TRANCHE PRICING")
    print(f"{'='*90}")
    print(f"\n{'Tranche':<10} {'Rating':<6} {'Spread':>8} {'B/E Spd':>8} "
          f"{'Excess':>8} {'EL%':>8} {'P(Loss)':>8} {'WAL':>5} {'Price':>8}")
    print("-" * 90)
    for _, row in pricing.iterrows():
        spread = f"{row['offered_spread_bps']:.0f}bp" if not row['is_equity'] else "Resid"
        print(f"{row['tranche']:<10} {row['rating']:<6} {spread:>8} "
              f"{row['breakeven_spread_bps']:>7.1f}bp "
              f"{row['excess_spread_bps']:>7.1f}bp "
              f"{row['expected_loss_pct']:>7.4f}% "
              f"{row['prob_of_loss_pct']:>7.2f}% "
              f"{row['wal_years']:>4.1f} "
              f"${row['dollar_price']:>6.2f}")
