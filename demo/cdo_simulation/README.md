# CDO Simulation — Collateralized Debt Obligation from 10,000 Loans

Educational CDO construction and analysis tool for finance coursework.

## Overview

This simulation constructs a realistic CDO from a diversified pool of 10,000 loans, including:

- **Loan Pool**: 10K loans across 5 asset types (prime/subprime mortgages, auto loans, corporate loans, credit card ABS) with realistic attributes (FICO, LTV, DTI, geographic region, credit ratings)
- **Default Model**: Multi-factor Gaussian copula model (Li, 2000) with systematic, sector, and idiosyncratic risk factors — the same framework used by rating agencies
- **CDO Structure**: 6-tranche capital structure (AAA through Equity) with realistic attachment/detachment points, OC/IC tests, and a full cash flow waterfall
- **Monte Carlo Simulation**: Thousands of correlated default scenarios with period-by-period waterfall
- **Pricing**: Break-even spreads, fair value, and equity IRR calculation
- **Sensitivity Analysis**: Demonstrates how correlation assumptions affect tranche risk (key lesson from 2008)

## Quick Start

```bash
cd demo/cdo_simulation/src/main/python

# Basic run (5,000 scenarios, 5-year horizon)
python run_simulation.py

# With correlation sensitivity analysis
python run_simulation.py --sensitivity

# Custom parameters
python run_simulation.py --scenarios 10000 --horizon 7 --loans 10000 --seed 42
```

## Requirements

- Python 3.8+
- NumPy
- Pandas
- SciPy

## Module Structure

| File | Description |
|------|-------------|
| `loan_generator.py` | Generates 10K loans with realistic attributes |
| `default_model.py` | Gaussian copula correlated default simulation |
| `cdo_structure.py` | CDO tranching, waterfall engine, and analytics |
| `cdo_pricing.py` | Tranche pricing and IRR computation |
| `run_simulation.py` | Full end-to-end pipeline |

## CDO Capital Structure

| Tranche | Rating | Size | Attachment | Spread |
|---------|--------|------|------------|--------|
| Class A | AAA | 62% | 38% | 120bp |
| Class B | AA | 10% | 28% | 175bp |
| Class C | A | 8% | 20% | 250bp |
| Class D | BBB | 8% | 12% | 400bp |
| Class E | BB | 5% | 7% | 650bp |
| Equity | NR | 7% | 0% | Residual |

## Key Concepts Demonstrated

1. **Credit Enhancement**: Senior tranches are protected by subordination of junior tranches
2. **Correlation Risk**: Higher default correlation increases senior tranche risk while reducing equity risk
3. **Waterfall Mechanics**: Cash flows distributed top-down; losses absorbed bottom-up
4. **Gaussian Copula**: The standard model for pricing CDOs (and its limitations)
5. **Tranche Pricing**: Break-even spread, expected loss, probability of impairment
