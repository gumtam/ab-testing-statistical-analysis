import pandas as pd
import numpy as np
from statsmodels.stats.proportion import proportions_ztest

df = pd.read_csv("marketing_AB.csv", index_col=0)

ad = df[df['test group'] == 'ad']['converted'].values.copy()
psa = df[df['test group'] == 'psa']['converted'].values.copy()

np.random.seed(42)
np.random.shuffle(ad)
np.random.shuffle(psa)

# Simulate "peeking" at the data every 500 samples per group
check_points = np.arange(500, min(len(ad), len(psa)), 500)
first_significant_at = None
results = []

for n in check_points:
    ad_sample = ad[:n]
    psa_sample = psa[:n]

    successes = np.array([ad_sample.sum(), psa_sample.sum()])
    n_obs = np.array([len(ad_sample), len(psa_sample)])

    if successes[0] == 0 or successes[1] == 0:
        continue

    z_stat, p_value = proportions_ztest(successes, n_obs)
    results.append({'n_per_group': n, 'p_value': p_value})

    if p_value < 0.05 and first_significant_at is None:
        first_significant_at = n

results_df = pd.DataFrame(results)
print(results_df.head(20).to_string(index=False))
print(f"\nFirst reached p < 0.05 at n = {first_significant_at} per group")
print(f"But the 'correct' planned sample size (from power analysis) was 5,588 per group")