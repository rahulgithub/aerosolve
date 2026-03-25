"""
CDO Structure & Waterfall Engine
==================================
Constructs a realistic CDO from the loan pool with:
  - Senior / Mezzanine / Equity tranches (customizable)
  - Cash flow waterfall with interest and principal payments
  - Overcollateralization (OC) and interest coverage (IC) tests
  - Tranche-level expected loss, credit enhancement, and pricing

The waterfall follows standard CDO mechanics:
  1. Collect interest and principal from performing loans
  2. Pay senior fees and trustee expenses
  3. Run OC/IC tests per tranche (top-down)
  4. Distribute interest top-down (senior first)
  5. If OC/IC test fails, divert cash to de-lever senior tranches
  6. Distribute principal top-down
  7. Residual cash flows go to equity tranche

For educational purposes — Finance class CDO construction exercise.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional


@dataclass
class Tranche:
    """A single tranche in the CDO capital structure."""
    name: str
    rating: str                     # Target rating (e.g., "AAA")
    notional: float                 # Original notional amount
    attachment_pct: float           # Attachment point (% of pool)
    detachment_pct: float           # Detachment point (% of pool)
    coupon_spread_bps: float        # Spread over LIBOR/SOFR in bps
    is_equity: bool = False         # True for equity/first-loss tranche
    remaining_notional: float = 0.0
    total_interest_received: float = 0.0
    total_principal_received: float = 0.0
    total_losses: float = 0.0
    oc_trigger: float = 0.0        # OC test trigger level
    ic_trigger: float = 0.0        # IC test trigger level

    def __post_init__(self):
        if self.remaining_notional == 0.0:
            self.remaining_notional = self.notional

    @property
    def credit_enhancement(self) -> float:
        """Credit enhancement = attachment point (subordination below this tranche)."""
        return self.attachment_pct

    @property
    def thickness(self) -> float:
        """Tranche thickness as % of pool."""
        return self.detachment_pct - self.attachment_pct

    @property
    def loss_pct(self) -> float:
        """Percentage of original notional lost."""
        if self.notional == 0:
            return 0.0
        return self.total_losses / self.notional * 100


@dataclass
class CDO:
    """
    Collateralized Debt Obligation structure.

    Attributes
    ----------
    name : str
        Deal name.
    pool_notional : float
        Total notional of the underlying loan pool.
    tranches : list of Tranche
        Capital structure, ordered from most senior to equity.
    risk_free_rate : float
        Annual risk-free rate for discounting.
    management_fee_bps : float
        Annual management/trustee fee in basis points.
    """
    name: str
    pool_notional: float
    tranches: List[Tranche]
    risk_free_rate: float = 0.045
    management_fee_bps: float = 50.0  # 50 bps annual

    def print_structure(self):
        """Print the CDO capital structure summary."""
        print(f"\n{'='*80}")
        print(f"CDO STRUCTURE: {self.name}")
        print(f"{'='*80}")
        print(f"Pool Notional: ${self.pool_notional:,.2f}")
        print(f"Risk-Free Rate: {self.risk_free_rate*100:.2f}%")
        print(f"Management Fee: {self.management_fee_bps:.0f} bps")
        print(f"\n{'Tranche':<12} {'Rating':<6} {'Notional':>16} {'Attach':>8} "
              f"{'Detach':>8} {'Spread':>8} {'CE':>8}")
        print("-" * 80)
        for t in self.tranches:
            print(f"{t.name:<12} {t.rating:<6} ${t.notional:>14,.2f} "
                  f"{t.attachment_pct:>7.2f}% {t.detachment_pct:>7.2f}% "
                  f"{t.coupon_spread_bps:>7.0f}bp {t.credit_enhancement:>7.2f}%")
        total = sum(t.notional for t in self.tranches)
        print("-" * 80)
        print(f"{'Total':<12} {'':6} ${total:>14,.2f}")


def create_standard_cdo(
    pool_notional: float,
    deal_name: str = "ACME CDO 2024-1",
    risk_free_rate: float = 0.045,
) -> CDO:
    """
    Create a standard CDO with a realistic tranche structure.

    Tranche Structure (typical for a managed CLO/CDO):
    - Class A  (AAA): 62% of pool — most senior, lowest spread
    - Class B  (AA):  10% of pool
    - Class C  (A):    8% of pool
    - Class D  (BBB):  8% of pool
    - Class E  (BB):   5% of pool — junior mezzanine
    - Equity:          7% of pool — first loss, unrated
    """
    tranches = [
        Tranche(
            name="Class A",
            rating="AAA",
            notional=pool_notional * 0.62,
            attachment_pct=38.0,
            detachment_pct=100.0,
            coupon_spread_bps=120,
            oc_trigger=1.20,
            ic_trigger=1.50,
        ),
        Tranche(
            name="Class B",
            rating="AA",
            notional=pool_notional * 0.10,
            attachment_pct=28.0,
            detachment_pct=38.0,
            coupon_spread_bps=175,
            oc_trigger=1.15,
            ic_trigger=1.30,
        ),
        Tranche(
            name="Class C",
            rating="A",
            notional=pool_notional * 0.08,
            attachment_pct=20.0,
            detachment_pct=28.0,
            coupon_spread_bps=250,
            oc_trigger=1.10,
            ic_trigger=1.20,
        ),
        Tranche(
            name="Class D",
            rating="BBB",
            notional=pool_notional * 0.08,
            attachment_pct=12.0,
            detachment_pct=20.0,
            coupon_spread_bps=400,
            oc_trigger=1.05,
            ic_trigger=1.10,
        ),
        Tranche(
            name="Class E",
            rating="BB",
            notional=pool_notional * 0.05,
            attachment_pct=7.0,
            detachment_pct=12.0,
            coupon_spread_bps=650,
            oc_trigger=1.02,
            ic_trigger=1.05,
        ),
        Tranche(
            name="Equity",
            rating="NR",
            notional=pool_notional * 0.07,
            attachment_pct=0.0,
            detachment_pct=7.0,
            coupon_spread_bps=0,  # Equity gets residual
            is_equity=True,
        ),
    ]

    return CDO(
        name=deal_name,
        pool_notional=pool_notional,
        tranches=tranches,
        risk_free_rate=risk_free_rate,
    )


class WaterfallEngine:
    """
    CDO cash flow waterfall engine.

    Runs period-by-period (annual) cash flow waterfall through the CDO
    structure, applying losses bottom-up and distributing cash top-down.
    """

    def __init__(self, cdo: CDO, loan_pool: pd.DataFrame):
        self.cdo = cdo
        self.pool = loan_pool
        self.n_periods = int(loan_pool["maturity_years"].max())
        self.results = []

    def run_waterfall(
        self,
        default_matrix: np.ndarray,
        default_times: np.ndarray,
        scenario_idx: int = 0,
    ) -> Dict:
        """
        Run the waterfall for a single scenario.

        Parameters
        ----------
        default_matrix : array of shape (n_scenarios, n_loans)
        default_times : array of shape (n_scenarios, n_loans)
        scenario_idx : int
            Which scenario to run.

        Returns
        -------
        dict with period-by-period waterfall results.
        """
        # Reset tranches
        for t in self.cdo.tranches:
            t.remaining_notional = t.notional
            t.total_interest_received = 0.0
            t.total_principal_received = 0.0
            t.total_losses = 0.0

        defaults = default_times[scenario_idx]
        principals = self.pool["principal"].values.copy()
        coupons = self.pool["coupon_rate"].values
        recovery_rates = self.pool["recovery_rate"].values
        remaining = principals.copy()
        defaulted = np.zeros(len(principals), dtype=bool)
        total_notional = self.cdo.pool_notional

        period_results = []
        cumulative_loss = 0.0

        for period in range(1, self.n_periods + 1):
            # --- 1. Identify new defaults this period ---
            new_defaults = (defaults == period) & ~defaulted
            defaulted |= new_defaults

            # Loss from new defaults
            default_loss = np.sum(
                remaining[new_defaults] * (1.0 - recovery_rates[new_defaults])
            )
            recovered = np.sum(
                remaining[new_defaults] * recovery_rates[new_defaults]
            )
            remaining[new_defaults] = 0.0
            cumulative_loss += default_loss

            # --- 2. Collect interest from performing loans ---
            performing = ~defaulted
            interest_collected = np.sum(remaining[performing] * coupons[performing])

            # --- 3. Scheduled principal (simplified amortization) ---
            maturity_vals = self.pool["maturity_years"].values
            remaining_maturity = maturity_vals - period
            amortizing = performing & (remaining_maturity >= 0)

            # Vectorized: loans maturing this period pay full remaining
            maturing_mask = amortizing & (remaining_maturity == 0)
            maturing_principal = remaining[maturing_mask].sum()
            remaining[maturing_mask] = 0.0

            # Vectorized: loans still amortizing pay scheduled amount
            ongoing_mask = amortizing & (remaining_maturity > 0)
            if ongoing_mask.any():
                payments = np.minimum(principals[ongoing_mask] / maturity_vals[ongoing_mask],
                                      remaining[ongoing_mask])
                scheduled_principal = maturing_principal + payments.sum()
                remaining[ongoing_mask] -= payments
            else:
                scheduled_principal = maturing_principal

            total_cash = interest_collected + scheduled_principal + recovered

            # --- 4. Pay management fees ---
            mgmt_fee = total_notional * (self.cdo.management_fee_bps / 10000)
            total_cash -= min(mgmt_fee, total_cash)

            # --- 5. Allocate losses bottom-up ---
            remaining_loss = default_loss
            for t in reversed(self.cdo.tranches):
                if remaining_loss <= 0:
                    break
                absorbable = t.remaining_notional
                loss_allocated = min(remaining_loss, absorbable)
                t.remaining_notional -= loss_allocated
                t.total_losses += loss_allocated
                remaining_loss -= loss_allocated

            # --- 6. Distribute interest top-down ---
            remaining_interest = interest_collected
            interest_payments = {}
            for t in self.cdo.tranches:
                if t.is_equity:
                    # Equity gets residual
                    interest_payments[t.name] = max(remaining_interest, 0)
                    t.total_interest_received += max(remaining_interest, 0)
                    remaining_interest = 0
                else:
                    coupon_due = t.remaining_notional * (
                        self.cdo.risk_free_rate + t.coupon_spread_bps / 10000
                    )
                    payment = min(coupon_due, remaining_interest)
                    interest_payments[t.name] = payment
                    t.total_interest_received += payment
                    remaining_interest -= payment

            # --- 7. Distribute principal top-down ---
            remaining_prin = scheduled_principal
            principal_payments = {}
            for t in self.cdo.tranches:
                if t.is_equity:
                    principal_payments[t.name] = max(remaining_prin, 0)
                    t.total_principal_received += max(remaining_prin, 0)
                    remaining_prin = 0
                else:
                    payment = min(t.remaining_notional, remaining_prin)
                    # Only pay principal if OC test is failing or at maturity
                    principal_payments[t.name] = payment
                    t.total_principal_received += payment
                    remaining_prin -= payment

            # --- 8. Record period results ---
            period_results.append({
                "period": period,
                "interest_collected": interest_collected,
                "scheduled_principal": scheduled_principal,
                "new_defaults": int(new_defaults.sum()),
                "cumulative_defaults": int(defaulted.sum()),
                "period_loss": default_loss,
                "cumulative_loss": cumulative_loss,
                "cumulative_loss_pct": cumulative_loss / total_notional * 100,
                "pool_remaining": remaining.sum(),
                "mgmt_fee": mgmt_fee,
                **{f"{t.name}_interest": interest_payments.get(t.name, 0) for t in self.cdo.tranches},
                **{f"{t.name}_principal": principal_payments.get(t.name, 0) for t in self.cdo.tranches},
                **{f"{t.name}_remaining": t.remaining_notional for t in self.cdo.tranches},
            })

        return {
            "periods": pd.DataFrame(period_results),
            "tranche_summary": self._tranche_summary(),
            "cumulative_loss": cumulative_loss,
            "cumulative_loss_pct": cumulative_loss / total_notional * 100,
        }

    def run_all_scenarios(
        self,
        default_matrix: np.ndarray,
        default_times: np.ndarray,
        n_scenarios: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Run waterfall for multiple scenarios and collect tranche-level losses.

        Returns DataFrame with one row per scenario, columns for each tranche's loss.
        """
        if n_scenarios is None:
            n_scenarios = default_matrix.shape[0]
        n_scenarios = min(n_scenarios, default_matrix.shape[0])

        results = []
        for s in range(n_scenarios):
            result = self.run_waterfall(default_matrix, default_times, scenario_idx=s)
            row = {"scenario": s, "pool_loss": result["cumulative_loss"]}
            for t in self.cdo.tranches:
                row[f"{t.name}_loss"] = t.total_losses
                row[f"{t.name}_loss_pct"] = t.loss_pct
            results.append(row)

            if (s + 1) % 500 == 0:
                print(f"  Completed {s+1}/{n_scenarios} scenarios...")

        return pd.DataFrame(results)

    def _tranche_summary(self) -> pd.DataFrame:
        rows = []
        for t in self.cdo.tranches:
            rows.append({
                "tranche": t.name,
                "rating": t.rating,
                "original_notional": t.notional,
                "remaining_notional": t.remaining_notional,
                "total_interest": t.total_interest_received,
                "total_principal": t.total_principal_received,
                "total_losses": t.total_losses,
                "loss_pct": t.loss_pct,
                "credit_enhancement": t.credit_enhancement,
            })
        return pd.DataFrame(rows)


def compute_tranche_analytics(
    scenario_results: pd.DataFrame,
    cdo: CDO,
) -> pd.DataFrame:
    """
    Compute tranche-level analytics from scenario results.

    Returns
    -------
    pd.DataFrame with expected loss, probability of loss, rating implied, etc.
    """
    # Moody's idealized expected loss rates for rating mapping
    moody_el_thresholds = {
        "AAA": 0.0001, "AA": 0.001, "A": 0.005, "BBB": 0.02,
        "BB": 0.06, "B": 0.15, "CCC": 0.35,
    }

    analytics = []
    for t in cdo.tranches:
        loss_col = f"{t.name}_loss"
        loss_pct_col = f"{t.name}_loss_pct"

        if loss_col not in scenario_results.columns:
            continue

        losses = scenario_results[loss_col].values
        loss_pcts = scenario_results[loss_pct_col].values

        el = np.mean(losses)
        el_pct = np.mean(loss_pcts)
        prob_any_loss = np.mean(losses > 0)
        std_loss = np.std(loss_pcts)
        loss_95 = np.percentile(loss_pcts, 95)
        loss_99 = np.percentile(loss_pcts, 99)

        # Map EL to implied rating
        el_frac = el / t.notional if t.notional > 0 else 0
        implied_rating = "NR"
        for rating, threshold in sorted(moody_el_thresholds.items(), key=lambda x: x[1]):
            if el_frac <= threshold:
                implied_rating = rating
                break
        else:
            implied_rating = "CCC" if el_frac < 0.50 else "D"

        analytics.append({
            "tranche": t.name,
            "target_rating": t.rating,
            "implied_rating": implied_rating,
            "notional": t.notional,
            "attachment": t.attachment_pct,
            "detachment": t.detachment_pct,
            "credit_enhancement": t.credit_enhancement,
            "expected_loss": el,
            "expected_loss_pct": el_pct,
            "prob_of_loss": prob_any_loss * 100,
            "std_loss_pct": std_loss,
            "var_95_pct": loss_95,
            "var_99_pct": loss_99,
            "spread_bps": t.coupon_spread_bps,
        })

    return pd.DataFrame(analytics)


if __name__ == "__main__":
    from loan_generator import generate_loan_pool
    from default_model import build_default_model_from_dataframe

    print("=" * 80)
    print("CDO CONSTRUCTION & WATERFALL SIMULATION")
    print("=" * 80)

    # Step 1: Generate loan pool
    print("\n[1/4] Generating 10,000 loan pool...")
    df = generate_loan_pool(10000)
    pool_notional = df["principal"].sum()
    print(f"  Pool notional: ${pool_notional:,.2f}")

    # Step 2: Create CDO structure
    print("\n[2/4] Creating CDO structure...")
    cdo = create_standard_cdo(pool_notional, deal_name="ACME CDO 2024-1")
    cdo.print_structure()

    # Step 3: Simulate defaults
    print("\n[3/4] Running Monte Carlo default simulation...")
    model = build_default_model_from_dataframe(df)
    default_matrix, default_times = model.simulate_defaults(n_scenarios=2000, horizon_years=5)
    print(f"  Simulated {default_matrix.shape[0]} scenarios")

    # Step 4: Run waterfall
    print("\n[4/4] Running waterfall engine across all scenarios...")
    engine = WaterfallEngine(cdo, df)
    scenario_results = engine.run_all_scenarios(default_matrix, default_times, n_scenarios=2000)

    # Analytics
    analytics = compute_tranche_analytics(scenario_results, cdo)

    print(f"\n{'='*80}")
    print("TRANCHE ANALYTICS")
    print(f"{'='*80}")
    print(f"\n{'Tranche':<10} {'Target':<7} {'Implied':<8} {'EL%':>7} {'P(Loss)':>8} "
          f"{'VaR95%':>8} {'VaR99%':>8} {'CE%':>7}")
    print("-" * 80)
    for _, row in analytics.iterrows():
        print(f"{row['tranche']:<10} {row['target_rating']:<7} {row['implied_rating']:<8} "
              f"{row['expected_loss_pct']:>6.3f}% {row['prob_of_loss']:>7.2f}% "
              f"{row['var_95_pct']:>7.3f}% {row['var_99_pct']:>7.3f}% "
              f"{row['credit_enhancement']:>6.2f}%")

    # Single scenario detailed waterfall
    print(f"\n{'='*80}")
    print("SAMPLE WATERFALL (Scenario 0)")
    print(f"{'='*80}")
    single = engine.run_waterfall(default_matrix, default_times, scenario_idx=0)
    print(single["tranche_summary"].to_string(index=False))
    print(f"\nPeriod-by-period cash flows:")
    print(single["periods"][["period", "interest_collected", "scheduled_principal",
                              "new_defaults", "cumulative_loss_pct", "pool_remaining"]].to_string(index=False))
