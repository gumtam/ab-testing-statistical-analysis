import pandas as pd
import numpy as np
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

df = pd.read_csv("marketing_AB.csv", index_col=0)

# Split into two groups
ad = df[df['test group'] == 'ad']['converted']
psa = df[df['test group'] == 'psa']['converted']

# Counts needed for the z-test
successes = np.array([ad.sum(), psa.sum()])       # number of conversions in each group
n_obs = np.array([len(ad), len(psa)])              # size of each group

# --- Hypothesis test: two-proportion z-test ---
z_stat, p_value = proportions_ztest(successes, n_obs)
print(f"Z-statistic: {z_stat:.4f}")
print(f"P-value: {p_value:.10f}")

# --- Effect size (Cohen's h, for proportions) ---
p1 = ad.mean()
p2 = psa.mean()
effect_size = proportion_effectsize(p1, p2)
print(f"Conversion rate - ad: {p1:.4f}, psa: {p2:.4f}")
print(f"Effect size (Cohen's h): {effect_size:.4f}")

# --- Required sample size for this effect size ---
# (what sample size WOULD have been needed to detect this effect at 80% power)
analysis = NormalIndPower()
required_n = analysis.solve_power(effect_size=effect_size, alpha=0.05, power=0.8, ratio=1.0)
print(f"Required sample size per group (80% power, alpha=0.05): {required_n:.0f}")