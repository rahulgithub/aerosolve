"""
Correlated Default Model for CDO Simulation
=============================================
Implements a Gaussian copula model (Li, 2000) for simulating correlated defaults
across the loan pool. This is the same framework used by rating agencies and
banks for CDO pricing pre-2008 (and still widely taught).

Also implements a multi-factor extension with systematic (market-wide),
sector, and idiosyncratic risk factors.

For educational purposes — Finance class CDO construction exercise.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Tuple, Optional


class GaussianCopulaDefaultModel:
    """
    Single-factor and multi-factor Gaussian copula default model.

    The key idea: each borrower i has a latent variable:
        X_i = sqrt(rho) * M + sqrt(1 - rho) * epsilon_i

    where M ~ N(0,1) is the systematic factor and epsilon_i ~ N(0,1) is
    the idiosyncratic factor. Borrower i defaults if X_i < Phi^{-1}(PD_i).

    Multi-factor extension adds sector-level factors:
        X_i = a_i * M + b_i * S_j + c_i * epsilon_i
    where S_j is the sector factor and a^2 + b^2 + c^2 = 1.
    """

    def __init__(
        self,
        default_probabilities: np.ndarray,
        correlation_matrix: Optional[np.ndarray] = None,
        asset_correlation: float = 0.20,
        sector_labels: Optional[np.ndarray] = None,
        sector_correlation: float = 0.10,
        recovery_rates: Optional[np.ndarray] = None,
        seed: int = 42,
    ):
        """
        Parameters
        ----------
        default_probabilities : array of shape (n_loans,)
            Annual probability of default for each loan.
        correlation_matrix : array of shape (n_loans, n_loans), optional
            Full pairwise correlation matrix. If None, uses factor model.
        asset_correlation : float
            Systematic (market) factor loading squared. Basel II uses ~0.12-0.24.
        sector_labels : array of str, optional
            Sector/type label for each loan (for multi-factor model).
        sector_correlation : float
            Sector factor loading squared.
        recovery_rates : array of shape (n_loans,)
            Recovery rate for each loan (fraction of principal).
        seed : int
            Random seed.
        """
        self.n_loans = len(default_probabilities)
        self.pd = default_probabilities
        self.default_thresholds = norm.ppf(default_probabilities)
        self.rho_market = asset_correlation
        self.rho_sector = sector_correlation
        self.sector_labels = sector_labels
        self.recovery_rates = recovery_rates if recovery_rates is not None else np.full(self.n_loans, 0.40)
        self.rng = np.random.default_rng(seed)

        # Precompute sector mappings
        if sector_labels is not None:
            self.unique_sectors = np.unique(sector_labels)
            self.sector_map = {s: i for i, s in enumerate(self.unique_sectors)}
            self.sector_indices = np.array([self.sector_map[s] for s in sector_labels])
        else:
            self.unique_sectors = None
            self.sector_indices = None

    def simulate_defaults(
        self,
        n_scenarios: int = 10000,
        horizon_years: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Monte Carlo simulation of correlated defaults.

        Parameters
        ----------
        n_scenarios : int
            Number of Monte Carlo scenarios.
        horizon_years : int
            Simulation horizon in years.

        Returns
        -------
        default_matrix : array of shape (n_scenarios, n_loans)
            Binary matrix: 1 if loan defaults in that scenario over the horizon.
        default_times : array of shape (n_scenarios, n_loans)
            Year of default (0 if no default). For defaulted loans, gives the
            year in which default occurs.
        """
        # Convert annual PD to cumulative PD over horizon
        # P(default by T) = 1 - (1 - PD_annual)^T
        cum_pd = 1.0 - (1.0 - self.pd) ** horizon_years
        cum_thresholds = norm.ppf(np.clip(cum_pd, 1e-10, 1.0 - 1e-10))

        default_matrix = np.zeros((n_scenarios, self.n_loans), dtype=np.int8)
        default_times = np.zeros((n_scenarios, self.n_loans), dtype=np.float32)

        for s in range(n_scenarios):
            # Draw systematic (market) factor
            M = self.rng.standard_normal()

            # Draw sector factors
            if self.unique_sectors is not None:
                S = self.rng.standard_normal(len(self.unique_sectors))
            else:
                S = None

            # Draw idiosyncratic factors
            epsilon = self.rng.standard_normal(self.n_loans)

            # Construct latent variable
            a = np.sqrt(self.rho_market)
            if S is not None:
                b = np.sqrt(self.rho_sector)
                c = np.sqrt(max(1.0 - self.rho_market - self.rho_sector, 0.01))
                sector_factors = S[self.sector_indices]
                X = a * M + b * sector_factors + c * epsilon
            else:
                c = np.sqrt(1.0 - self.rho_market)
                X = a * M + c * epsilon

            # Default if latent variable falls below threshold
            defaults = (X < cum_thresholds).astype(np.int8)
            default_matrix[s] = defaults

            # Assign default times vectorized
            defaulted_indices = np.where(defaults)[0]
            if len(defaulted_indices) > 0:
                for year in range(1, horizon_years + 1):
                    year_cum_pd = 1.0 - (1.0 - self.pd[defaulted_indices]) ** year
                    year_thresholds = norm.ppf(np.clip(year_cum_pd, 1e-10, 1.0 - 1e-10))
                    newly_assigned = (X[defaulted_indices] < year_thresholds) & (default_times[s, defaulted_indices] == 0)
                    default_times[s, defaulted_indices[newly_assigned]] = year

        return default_matrix, default_times

    def compute_portfolio_loss_distribution(
        self,
        principals: np.ndarray,
        default_matrix: np.ndarray,
    ) -> np.ndarray:
        """
        Compute portfolio loss for each scenario.

        Parameters
        ----------
        principals : array of shape (n_loans,)
            Outstanding principal for each loan.
        default_matrix : array of shape (n_scenarios, n_loans)
            Binary default indicator matrix.

        Returns
        -------
        losses : array of shape (n_scenarios,)
            Total portfolio loss in each scenario.
        """
        loss_given_default = principals * (1.0 - self.recovery_rates)
        losses = default_matrix @ loss_given_default
        return losses

    def loss_statistics(
        self,
        losses: np.ndarray,
        total_notional: float,
    ) -> dict:
        """Compute key loss distribution statistics."""
        return {
            "expected_loss": float(np.mean(losses)),
            "expected_loss_pct": float(np.mean(losses) / total_notional * 100),
            "std_loss": float(np.std(losses)),
            "loss_95th": float(np.percentile(losses, 95)),
            "loss_99th": float(np.percentile(losses, 99)),
            "loss_999th": float(np.percentile(losses, 99.9)),
            "max_loss": float(np.max(losses)),
            "total_notional": total_notional,
            "var_95_pct": float(np.percentile(losses, 95) / total_notional * 100),
            "var_99_pct": float(np.percentile(losses, 99) / total_notional * 100),
            "es_95": float(np.mean(losses[losses >= np.percentile(losses, 95)])),
            "es_99": float(np.mean(losses[losses >= np.percentile(losses, 99)])),
        }


def build_default_model_from_dataframe(
    df: pd.DataFrame,
    asset_correlation: float = 0.20,
    sector_correlation: float = 0.10,
    seed: int = 42,
) -> GaussianCopulaDefaultModel:
    """
    Construct a GaussianCopulaDefaultModel from a loan pool DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Loan pool DataFrame from loan_generator.
    asset_correlation : float
        Market factor correlation.
    sector_correlation : float
        Sector factor correlation.
    seed : int
        Random seed.

    Returns
    -------
    GaussianCopulaDefaultModel
    """
    return GaussianCopulaDefaultModel(
        default_probabilities=df["default_probability"].values,
        asset_correlation=asset_correlation,
        sector_labels=df["loan_type"].values,
        sector_correlation=sector_correlation,
        recovery_rates=df["recovery_rate"].values,
        seed=seed,
    )


if __name__ == "__main__":
    from loan_generator import generate_loan_pool

    print("Generating loan pool...")
    df = generate_loan_pool(10000)

    print("Building default model...")
    model = build_default_model_from_dataframe(df)

    print("Running 10,000 Monte Carlo scenarios (5-year horizon)...")
    default_matrix, default_times = model.simulate_defaults(n_scenarios=10000, horizon_years=5)

    losses = model.compute_portfolio_loss_distribution(
        df["principal"].values, default_matrix
    )

    stats = model.loss_statistics(losses, df["principal"].sum())

    print(f"\n{'='*60}")
    print("PORTFOLIO LOSS DISTRIBUTION")
    print(f"{'='*60}")
    print(f"Total Notional:     ${stats['total_notional']:>18,.2f}")
    print(f"Expected Loss:      ${stats['expected_loss']:>18,.2f} ({stats['expected_loss_pct']:.2f}%)")
    print(f"Std Dev of Loss:    ${stats['std_loss']:>18,.2f}")
    print(f"95th Pctile (VaR):  ${stats['loss_95th']:>18,.2f} ({stats['var_95_pct']:.2f}%)")
    print(f"99th Pctile (VaR):  ${stats['loss_99th']:>18,.2f} ({stats['var_99_pct']:.2f}%)")
    print(f"99.9th Pctile:      ${stats['loss_999th']:>18,.2f}")
    print(f"Expected Shortfall: ${stats['es_99']:>18,.2f} (99% ES)")
    print(f"Max Scenario Loss:  ${stats['max_loss']:>18,.2f}")
    print(f"\nDefault rate stats:")
    default_rates = default_matrix.sum(axis=1) / default_matrix.shape[1]
    print(f"  Mean default rate:   {default_rates.mean()*100:.2f}%")
    print(f"  Max default rate:    {default_rates.max()*100:.2f}%")
