# Economic Convergence Model: Can Belarus Reach Poland's Prosperity?

Panel-data study of what drives income growth and income levels in 17 non-commodity transition economies of Central & Eastern Europe, the Baltics and the CIS (2000–2024), with a focus on **FDI, trade openness and institutional quality (Rule of Law)**. The results are used to build a simple scenario forecast of Belarus's GDP per capita up to 2040.

## Research question

Which factors explain differences in income and growth between Belarus and its more successful neighbours (Poland, Czechia, the Baltics), and how much does the institutional gap matter?

## Data

| Source | What it provides |
| :--- | :--- |
| World Bank WDI (via `wbgapi`) | GDP per capita (PPP, constant $), FDI, investment, government spending, trade openness, inflation |
| World Bank WGI (`wgi.csv`) | Rule of Law governance estimate |

- **Sample:** 17 countries: BLR, POL, CZE, SVK, HUN, LTU, LVA, EST, ROU, BGR, HRV, SVN, UKR, ARM, GEO, MDA, SRB
- **Excluded:** large oil and gas exporters (RUS, KAZ, AZE), to avoid distortions from commodity rents
- **Period:** 2000–2024, 367 country-year observations in the final models

## Methods

All models are estimated with `linearmodels.PanelOLS` and standard errors clustered by country.

1. **Growth model** (`main.py`, `model_institutions.py`): GDP growth on lagged log GDP per capita (conditional convergence), 3-year average FDI, lagged Rule of Law, an FDI × Rule of Law interaction and lagged inflation, with **country and year fixed effects**.
2. **Income-level model** (`check_institutions.py`): log GDP per capita on Rule of Law, FDI, FDI × Rule of Law, lagged trade openness and lagged inflation, with **year effects** (cross-country comparison).
3. **Scenario forecast** (`plot_scenarios.py`): uses the income-level coefficients to project Belarus's GDP per capita to 2040 under three scenarios.

## Key findings

- **Conditional convergence is present.** In the growth model, richer countries grow more slowly: the coefficient on lagged log GDP per capita is negative and significant (p < 0.01).
- **Inflation hurts growth.** Lagged inflation has a significant negative effect (p < 0.01).
- **Rule of Law is the main factor for income levels.** In the level model, a one-point higher Rule of Law score is associated with about 0.35 log points higher GDP per capita (p ≈ 0.007). Model R² is about 0.59.
- **FDI and the FDI × Rule of Law interaction are not statistically significant** in either model, so this sample gives no solid evidence that FDI works better where institutions are stronger.
- **Trade openness** is positive but only marginally significant (p ≈ 0.07).

## Scenarios for Belarus (2025–2040)

| Scenario | Assumptions |
| :--- | :--- |
| 1. Institutional convergence | Rule of Law moves from Belarus's 2024 level (−1.27) to Poland's (0.54); trade openness +15 p.p. of GDP |
| 2. Inertial | Institutions and openness stay at 2024 levels |
| 3. Negative | Rule of Law falls to −1.65; trade openness −15 p.p. |

A background technology trend of 1.5% per year is assumed for Belarus and 2.5% for Poland. As a simple illustration, applying the estimated Rule of Law coefficient to the gap with Poland gives about +89% GDP per capita (≈ $29,100 → ≈ $55,100 PPP).

## Limitations

- The scenarios are **illustrations, not forecasts**: the trend growth rates and policy paths are assumptions, and the coefficient is applied as if the cross-country relationship were causal.
- The level model has no country fixed effects, so it can pick up unobserved differences between countries (geography, history, culture).
- The sample is small (17 countries, annual data), and Rule of Law is a perception-based index that moves slowly and may correlate with other omitted factors.
- Possible reverse causality (richer countries can afford better institutions) is not addressed, for example with instruments.

## Repository structure

```
main.py                      # downloads WDI data and estimates the base growth model
model_institutions.py        # growth model with Rule of Law and FDI x Rule of Law
check_institutions.py        # income-level model + Belarus-to-Poland institutional gap estimate
plot_charts.py               # convergence charts (BLR, POL, CZE, LTU)
plot_institutions_scatter.py # Rule of Law vs GDP per capita scatter plot
plot_scenarios.py            # 2025-2040 scenario chart for Belarus
panel_data_20_countries.csv  # raw panel data (20 countries)
panel_data_improved.csv      # macro panel with constructed lags and averages
wgi.csv                      # World Bank Rule of Law estimates
final_diploma_dataset.csv    # final merged dataset
*.png                        # generated figures
```

## How to run

```bash
pip install pandas numpy matplotlib linearmodels wbgapi

python main.py                  # base growth model (downloads data from the World Bank API)
python model_institutions.py    # growth model with institutions
python check_institutions.py    # income-level model and Belarus gap estimate
python plot_scenarios.py        # scenario chart
```

Scripts other than `main.py` use the CSV files in the repository and run offline. Run them from the repository root.

## Tools

Python, pandas, NumPy, linearmodels (PanelOLS), wbgapi, matplotlib.
