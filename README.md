# Marketing A/B Test Analysis

I analyzed a marketing A/B test dataset from Kaggle (588K users) to compare conversion rates between users who saw ads vs. users who saw a public service announcement (control group). Did both a standard frequentist test and a Bayesian analysis.

## Dataset

[Marketing A/B Testing](https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing) - 588,101 users total. 564,577 saw ads, 23,524 saw the PSA. Outcome is whether they converted or not.

## What I found

Ad group converted at 2.55%, PSA group at 1.79%. Ran a two-proportion z-test and got p < 0.0001, so technically "significant." But when I calculated the effect size (Cohen's h), it came out to 0.053, which is below even the "small effect" threshold by Cohen's own convention.

Turns out the sample size needed to detect this effect reliably was only about 5,600 per group, and the dataset had over 500K in the ad group alone. So the tiny p-value is mostly a function of having way more data than needed, not evidence that the effect is actually large.

I also ran a Bayesian version of the same comparison (Beta-Binomial model, Monte Carlo sampling) to get a more direct answer to "how likely is it that ads actually work better, and by how much." That gave P(ad > psa) ≈ 1.0, with the true uplift probably somewhere between 0.6 and 0.9 percentage points.

Main takeaway I'd point to: statistically significant doesn't mean practically significant, especially at this scale. The effect is real, just small.

## How I did it

- `01_explore.py` - loaded the data, checked group sizes and raw conversion rates
- `02_hypothesis.py` - two-proportion z-test, Cohen's h, and a power analysis to check what sample size would've actually been needed
- `03_bayesian.py` - Beta-Binomial posterior + Monte Carlo sampling for P(ad > psa) and a credible interval on the uplift

## Running it

pip install pandas numpy scipy statsmodels

Download `marketing_AB.csv` from the Kaggle link above and drop it in the project root (not included here, it's ~40MB).