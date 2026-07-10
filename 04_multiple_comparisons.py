import pandas as pd
import numpy as np
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multitest import multipletests

df = pd.read_csv("marketing_AB.csv", index_col=0)

days = df['most ads day'].unique()
results = []

for day in days:
    day_df = df[df['most ads day'] == day]
    ad = day_df[day_df['test group'] == 'ad']['converted']
    psa = day_df[day_df['test group'] == 'psa']['converted']

    if len(psa) < 30 or len(ad) < 30:  # skip if too few samples
        continue

    successes = np.array([ad.sum(), psa.sum()])
    n_obs = np.array([len(ad), len(psa)])
    z_stat, p_value = proportions_ztest(successes, n_obs)

    results.append({
        'day': day,
        'ad_rate': ad.mean(),
        'psa_rate': psa.mean(),
        'n_ad': len(ad),
        'n_psa': len(psa),
        'p_value': p_value
    })

results_df = pd.DataFrame(results).sort_values('day')
print(results_df.to_string(index=False))

# Multiple comparison correction
raw_pvals = results_df['p_value'].values
reject_bonf, pvals_bonf, _, _ = multipletests(raw_pvals, alpha=0.05, method='bonferroni')
reject_bh, pvals_bh, _, _ = multipletests(raw_pvals, alpha=0.05, method='fdr_bh')

results_df['p_bonferroni'] = pvals_bonf
results_df['significant_bonferroni'] = reject_bonf
results_df['p_benjamini_hochberg'] = pvals_bh
results_df['significant_bh'] = reject_bh

print("\nAfter correction:")
print(results_df[['day', 'p_value', 'p_bonferroni', 'significant_bonferroni', 'p_benjamini_hochberg', 'significant_bh']].to_string(index=False))