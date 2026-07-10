import pandas as pd
import numpy as np
from scipy import stats

df = pd.read_csv("marketing_AB.csv", index_col=0)

ad = df[df['test group'] == 'ad']['converted']
psa = df[df['test group'] == 'psa']['converted']

# Beta-Binomial model: prior Beta(1,1) = uninformative
# Posterior after seeing data: Beta(1 + successes, 1 + failures)
ad_successes, ad_failures = ad.sum(), len(ad) - ad.sum()
psa_successes, psa_failures = psa.sum(), len(psa) - psa.sum()

ad_posterior = stats.beta(1 + ad_successes, 1 + ad_failures)
psa_posterior = stats.beta(1 + psa_successes, 1 + psa_failures)

# Monte Carlo sampling from each posterior to estimate P(ad > psa)
np.random.seed(42)
n_samples = 100_000
ad_samples = ad_posterior.rvs(n_samples)
psa_samples = psa_posterior.rvs(n_samples)

prob_ad_better = (ad_samples > psa_samples).mean()
print(f"P(ad conversion rate > psa conversion rate): {prob_ad_better:.4f}")

# Expected uplift and credible interval
uplift = ad_samples - psa_samples
print(f"Expected uplift: {uplift.mean():.4f}")
print(f"95% credible interval for uplift: [{np.percentile(uplift, 2.5):.4f}, {np.percentile(uplift, 97.5):.4f}]")