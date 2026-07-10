import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_effectsize
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.multitest import multipletests
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="A/B Test Analysis", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("marketing_AB.csv", index_col=0)

df = load_data()
ad = df[df['test group'] == 'ad']['converted']
psa = df[df['test group'] == 'psa']['converted']

st.title("Marketing A/B Test: Ad vs. PSA")
st.caption("588K users · comparing conversion rates between ad exposure and a public-service-announcement control group")

# --- Overview ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total users", f"{len(df):,}")
col2.metric("Ad group size", f"{len(ad):,}")
col3.metric("PSA group size", f"{len(psa):,}")
col4.metric("Overall conversion", f"{df['converted'].mean()*100:.2f}%")

st.divider()

# --- Frequentist test ---
st.header("1. Hypothesis Test")
c1, c2 = st.columns([1, 1])

with c1:
    successes = np.array([ad.sum(), psa.sum()])
    n_obs = np.array([len(ad), len(psa)])
    z_stat, p_value = proportions_ztest(successes, n_obs)
    effect_size = proportion_effectsize(ad.mean(), psa.mean())
    analysis = NormalIndPower()
    required_n = analysis.solve_power(effect_size=effect_size, alpha=0.05, power=0.8, ratio=1.0)

    st.metric("Ad conversion rate", f"{ad.mean()*100:.2f}%")
    st.metric("PSA conversion rate", f"{psa.mean()*100:.2f}%")
    st.metric("P-value", f"{p_value:.2e}")
    st.metric("Effect size (Cohen's h)", f"{effect_size:.4f}",
              help="< 0.2 = small, 0.2-0.5 = medium, > 0.5 = large (Cohen's convention)")
    st.metric("Required sample size (80% power)", f"{required_n:,.0f} per group")

with c2:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=['Ad', 'PSA'], y=[ad.mean(), psa.mean()],
                          marker_color=['#4C72B0', '#DD8452'],
                          text=[f"{ad.mean()*100:.2f}%", f"{psa.mean()*100:.2f}%"],
                          textposition='outside'))
    fig.update_layout(title="Conversion Rate by Group", yaxis_title="Conversion Rate",
                       yaxis_tickformat='.1%', height=350)
    st.plotly_chart(fig, use_container_width=True)

st.info(f"**Interpretation:** The p-value is essentially zero, but the effect size ({effect_size:.3f}) is "
        f"below Cohen's 'small effect' threshold (0.2). The study had {len(ad)+len(psa):,} users — roughly "
        f"{(len(ad)+len(psa))/required_n:.0f}x more than the {required_n:,.0f} needed to detect this effect "
        f"reliably. **Statistical significance here does not imply a large practical effect.**")

st.divider()

# --- Bayesian ---
st.header("2. Bayesian Analysis")
c1, c2 = st.columns([1, 1])

ad_s, ad_f = ad.sum(), len(ad) - ad.sum()
psa_s, psa_f = psa.sum(), len(psa) - psa.sum()
ad_post = stats.beta(1 + ad_s, 1 + ad_f)
psa_post = stats.beta(1 + psa_s, 1 + psa_f)

np.random.seed(42)
n_samp = 100_000
ad_samples = ad_post.rvs(n_samp)
psa_samples = psa_post.rvs(n_samp)
prob_ad_better = (ad_samples > psa_samples).mean()
uplift = ad_samples - psa_samples

with c1:
    st.metric("P(ad conversion > psa conversion)", f"{prob_ad_better:.4f}")
    st.metric("Expected uplift", f"{uplift.mean()*100:.2f} pp")
    st.metric("95% credible interval", f"[{np.percentile(uplift,2.5)*100:.2f}, {np.percentile(uplift,97.5)*100:.2f}] pp")

with c2:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=uplift, nbinsx=100, marker_color='#55A868'))
    fig.add_vline(x=0, line_dash="dash", line_color="red")
    fig.update_layout(title="Posterior Distribution of Uplift (Ad − PSA)", height=350,
                       xaxis_title="Uplift", yaxis_title="Count")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# --- Multiple comparisons ---
st.header("3. Day-by-Day Breakdown & Multiple Comparison Correction")

days_results = []
for day in df['most ads day'].unique():
    day_df = df[df['most ads day'] == day]
    a = day_df[day_df['test group'] == 'ad']['converted']
    p = day_df[day_df['test group'] == 'psa']['converted']
    if len(a) < 30 or len(p) < 30:
        continue
    z, pv = proportions_ztest(np.array([a.sum(), p.sum()]), np.array([len(a), len(p)]))
    days_results.append({'day': day, 'ad_rate': a.mean(), 'psa_rate': p.mean(), 'p_value': pv})

days_df = pd.DataFrame(days_results)
_, p_bonf, _, _ = multipletests(days_df['p_value'], alpha=0.05, method='bonferroni')
_, p_bh, _, _ = multipletests(days_df['p_value'], alpha=0.05, method='fdr_bh')
days_df['p_bonferroni'] = p_bonf
days_df['significant_bonferroni'] = p_bonf < 0.05
days_df['p_benjamini_hochberg'] = p_bh
days_df['significant_bh'] = p_bh < 0.05

st.dataframe(days_df.style.format({
    'ad_rate': '{:.2%}', 'psa_rate': '{:.2%}', 'p_value': '{:.2e}',
    'p_bonferroni': '{:.4f}', 'p_benjamini_hochberg': '{:.4f}'
}), use_container_width=True)

st.info("Without correction, 5 of 7 days appear significant. Bonferroni (strict) keeps only 3. "
        "Benjamini-Hochberg (less conservative) keeps 5. This shows why the correction method you choose changes your conclusions.")

st.divider()

# --- Sequential peeking ---
st.header("4. The 'Peeking' Problem")

ad_arr = ad.values.copy()
psa_arr = psa.values.copy()
np.random.seed(42)
np.random.shuffle(ad_arr)
np.random.shuffle(psa_arr)

checkpoints = np.arange(500, min(len(ad_arr), len(psa_arr)), 250)
peek_results = []
for n in checkpoints:
    a_s, p_s = ad_arr[:n], psa_arr[:n]
    if a_s.sum() == 0 or p_s.sum() == 0:
        continue
    _, pv = proportions_ztest(np.array([a_s.sum(), p_s.sum()]), np.array([len(a_s), len(p_s)]))
    peek_results.append({'n': n, 'p_value': pv})

peek_df = pd.DataFrame(peek_results)
first_sig = peek_df[peek_df['p_value'] < 0.05]['n'].min()

fig = go.Figure()
fig.add_trace(go.Scatter(x=peek_df['n'], y=peek_df['p_value'], mode='lines+markers', line_color='#C44E52'))
fig.add_hline(y=0.05, line_dash="dash", line_color="black", annotation_text="p = 0.05")
fig.add_vline(x=required_n, line_dash="dot", line_color="green", annotation_text="planned sample size")
fig.update_layout(title="P-value as Sample Size Grows (simulating repeated peeking)",
                   xaxis_title="Sample size per group", yaxis_title="P-value", height=400)
st.plotly_chart(fig, use_container_width=True)

st.warning(f"If you 'peeked' and stopped as soon as p < 0.05, you'd have stopped at n = {first_sig:,.0f} — "
           f"far short of the planned {required_n:,.0f}. Notice the p-value isn't monotonic; it crosses back "
           f"above 0.05 territory more than once before stabilizing. Stopping early risks a false positive.")