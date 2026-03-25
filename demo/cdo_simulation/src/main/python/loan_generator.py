"""
Loan Generator for CDO Simulation
==================================
Generates a realistic pool of 10,000 loans with correlated default behavior.
Loan characteristics are modeled after residential mortgage-backed securities (RMBS)
and corporate loan pools commonly used in CDO structures.

For educational purposes — Finance class CDO construction exercise.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class LoanType(Enum):
    PRIME_MORTGAGE = "prime_mortgage"
    SUBPRIME_MORTGAGE = "subprime_mortgage"
    AUTO_LOAN = "auto_loan"
    CORPORATE_LOAN = "corporate_loan"
    CREDIT_CARD_ABS = "credit_card_abs"


class CreditRating(Enum):
    AAA = "AAA"
    AA = "AA"
    A = "A"
    BBB = "BBB"
    BB = "BB"
    B = "B"
    CCC = "CCC"


# Moody's-style 1-year default probabilities by rating (approximate historical averages)
RATING_DEFAULT_PROBS = {
    CreditRating.AAA: 0.0001,
    CreditRating.AA: 0.0008,
    CreditRating.A: 0.0024,
    CreditRating.BBB: 0.0108,
    CreditRating.BB: 0.0431,
    CreditRating.B: 0.0921,
    CreditRating.CCC: 0.2645,
}

# Recovery rates by loan type (fraction of principal recovered after default)
RECOVERY_RATES = {
    LoanType.PRIME_MORTGAGE: {"mean": 0.55, "std": 0.15},
    LoanType.SUBPRIME_MORTGAGE: {"mean": 0.35, "std": 0.20},
    LoanType.AUTO_LOAN: {"mean": 0.50, "std": 0.15},
    LoanType.CORPORATE_LOAN: {"mean": 0.40, "std": 0.25},
    LoanType.CREDIT_CARD_ABS: {"mean": 0.20, "std": 0.10},
}


@dataclass
class Loan:
    loan_id: int
    loan_type: LoanType
    principal: float              # Original principal balance
    coupon_rate: float            # Annual coupon rate
    maturity_years: int           # Loan term in years
    credit_rating: CreditRating
    fico_score: int               # Borrower FICO (for mortgages/consumer)
    ltv_ratio: float              # Loan-to-value ratio
    dti_ratio: float              # Debt-to-income ratio
    geographic_region: str
    origination_year: int
    default_probability: float    # Annual PD
    recovery_rate: float          # Expected recovery given default
    spread_bps: float             # Spread over risk-free rate in basis points
    remaining_balance: float = 0.0
    is_defaulted: bool = False
    default_time: Optional[float] = None  # Year of default (if any)

    def __post_init__(self):
        if self.remaining_balance == 0.0:
            self.remaining_balance = self.principal


REGIONS = [
    "Northeast", "Southeast", "Midwest", "Southwest",
    "West_Coast", "Mountain", "Mid_Atlantic", "Pacific_NW"
]

# Regional economic correlation factors (affects correlated defaults)
REGION_WEIGHTS = {
    "Northeast": 0.15, "Southeast": 0.12, "Midwest": 0.10,
    "Southwest": 0.11, "West_Coast": 0.18, "Mountain": 0.08,
    "Mid_Atlantic": 0.14, "Pacific_NW": 0.12,
}


def generate_loan_pool(
    n_loans: int = 10000,
    seed: int = 42,
    composition: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Generate a diversified pool of loans for CDO collateral.

    Parameters
    ----------
    n_loans : int
        Number of loans to generate (default 10,000).
    seed : int
        Random seed for reproducibility.
    composition : dict, optional
        Loan type mix as {LoanType: fraction}. If None, uses a realistic mix.

    Returns
    -------
    pd.DataFrame
        DataFrame with one row per loan and all loan attributes.
    """
    rng = np.random.default_rng(seed)

    if composition is None:
        composition = {
            LoanType.PRIME_MORTGAGE: 0.35,
            LoanType.SUBPRIME_MORTGAGE: 0.20,
            LoanType.AUTO_LOAN: 0.15,
            LoanType.CORPORATE_LOAN: 0.20,
            LoanType.CREDIT_CARD_ABS: 0.10,
        }

    loans = []
    loan_id = 0

    for loan_type, fraction in composition.items():
        n_type = int(n_loans * fraction)

        for _ in range(n_type):
            loan = _generate_single_loan(loan_id, loan_type, rng)
            loans.append(loan)
            loan_id += 1

    # Fill any remainder due to rounding
    while len(loans) < n_loans:
        lt = rng.choice(list(composition.keys()))
        loans.append(_generate_single_loan(loan_id, lt, rng))
        loan_id += 1

    df = pd.DataFrame([vars(l) for l in loans])
    df["loan_type"] = df["loan_type"].apply(lambda x: x.value)
    df["credit_rating"] = df["credit_rating"].apply(lambda x: x.value)
    return df


def _generate_single_loan(loan_id: int, loan_type: LoanType, rng) -> Loan:
    """Generate a single loan with realistic attributes based on type."""

    region = rng.choice(REGIONS)

    if loan_type == LoanType.PRIME_MORTGAGE:
        principal = rng.uniform(150_000, 750_000)
        fico = int(np.clip(rng.normal(740, 40), 680, 850))
        ltv = rng.uniform(0.60, 0.80)
        dti = rng.uniform(0.20, 0.36)
        maturity = rng.choice([15, 30])
        coupon = rng.uniform(0.035, 0.055)
        rating = _fico_to_rating(fico, rng)
        spread = rng.uniform(80, 200)

    elif loan_type == LoanType.SUBPRIME_MORTGAGE:
        principal = rng.uniform(80_000, 400_000)
        fico = int(np.clip(rng.normal(620, 50), 500, 680))
        ltv = rng.uniform(0.80, 1.05)  # Some underwater
        dti = rng.uniform(0.35, 0.55)
        maturity = rng.choice([15, 30], p=[0.1, 0.9])
        coupon = rng.uniform(0.06, 0.10)
        rating = _fico_to_rating(fico, rng)
        spread = rng.uniform(300, 600)

    elif loan_type == LoanType.AUTO_LOAN:
        principal = rng.uniform(10_000, 65_000)
        fico = int(np.clip(rng.normal(690, 60), 550, 820))
        ltv = rng.uniform(0.85, 1.10)
        dti = rng.uniform(0.15, 0.45)
        maturity = rng.choice([3, 4, 5, 6, 7])
        coupon = rng.uniform(0.04, 0.09)
        rating = _fico_to_rating(fico, rng)
        spread = rng.uniform(150, 400)

    elif loan_type == LoanType.CORPORATE_LOAN:
        principal = rng.uniform(500_000, 10_000_000)
        fico = 0  # Not applicable
        ltv = rng.uniform(0.40, 0.75)
        dti = rng.uniform(0.25, 0.60)
        maturity = rng.choice([3, 5, 7, 10])
        coupon = rng.uniform(0.04, 0.08)
        rating = rng.choice(list(CreditRating), p=[0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05])
        spread = rng.uniform(100, 500)

    else:  # CREDIT_CARD_ABS
        principal = rng.uniform(5_000, 50_000)
        fico = int(np.clip(rng.normal(700, 55), 550, 800))
        ltv = 1.0  # Unsecured
        dti = rng.uniform(0.20, 0.50)
        maturity = rng.choice([3, 5])
        coupon = rng.uniform(0.12, 0.22)
        rating = _fico_to_rating(fico, rng)
        spread = rng.uniform(200, 500)

    origination_year = int(rng.choice([2020, 2021, 2022, 2023, 2024]))

    default_prob = RATING_DEFAULT_PROBS[rating]
    # Adjust PD based on LTV and DTI
    ltv_adj = max(0, (ltv - 0.80)) * 0.15
    dti_adj = max(0, (dti - 0.40)) * 0.10
    default_prob = min(default_prob * (1 + ltv_adj + dti_adj), 0.50)

    rec = RECOVERY_RATES[loan_type]
    recovery = np.clip(rng.normal(rec["mean"], rec["std"]), 0.0, 0.95)

    return Loan(
        loan_id=loan_id,
        loan_type=loan_type,
        principal=round(principal, 2),
        coupon_rate=round(coupon, 5),
        maturity_years=maturity,
        credit_rating=rating,
        fico_score=fico,
        ltv_ratio=round(ltv, 4),
        dti_ratio=round(dti, 4),
        geographic_region=region,
        origination_year=origination_year,
        default_probability=round(default_prob, 6),
        recovery_rate=round(recovery, 4),
        spread_bps=round(spread, 1),
    )


def _fico_to_rating(fico: int, rng) -> CreditRating:
    """Map FICO score to an approximate credit rating with some noise."""
    if fico >= 760:
        return rng.choice([CreditRating.AAA, CreditRating.AA], p=[0.4, 0.6])
    elif fico >= 720:
        return rng.choice([CreditRating.AA, CreditRating.A], p=[0.3, 0.7])
    elif fico >= 680:
        return rng.choice([CreditRating.A, CreditRating.BBB], p=[0.4, 0.6])
    elif fico >= 640:
        return rng.choice([CreditRating.BBB, CreditRating.BB], p=[0.5, 0.5])
    elif fico >= 580:
        return rng.choice([CreditRating.BB, CreditRating.B], p=[0.6, 0.4])
    else:
        return rng.choice([CreditRating.B, CreditRating.CCC], p=[0.5, 0.5])


if __name__ == "__main__":
    df = generate_loan_pool(10000)
    print(f"Generated {len(df)} loans")
    print(f"\nLoan type distribution:\n{df['loan_type'].value_counts()}")
    print(f"\nCredit rating distribution:\n{df['credit_rating'].value_counts().sort_index()}")
    print(f"\nTotal pool notional: ${df['principal'].sum():,.2f}")
    print(f"Weighted avg coupon: {(df['coupon_rate'] * df['principal']).sum() / df['principal'].sum():.4f}")
    print(f"Weighted avg spread: {(df['spread_bps'] * df['principal']).sum() / df['principal'].sum():.1f} bps")
    df.to_csv("loan_pool.csv", index=False)
    print("\nSaved to loan_pool.csv")
