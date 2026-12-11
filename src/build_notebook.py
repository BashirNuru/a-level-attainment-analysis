"""Builds the project notebook (cells below) and writes it to disk."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Who gets the grades? A statistical analysis of 16–19 attainment in England

**Data science project — Department for Education *16 to 19 performance: 2025/26* release**
Author: Bashir Omondi Nuru

---

## 1. Project overview

England publishes detailed open data on the results of every student who finishes 16–19 education.
This project uses the Department for Education (DfE) release to ask **who achieves the highest A level grades, how that has
changed over the last decade, and how much of the difference between schools and colleges is explained by
who they teach rather than how well they teach.**

### Research questions

| # | Question | Main technique |
|---|---|---|
| RQ1 | How has average A level attainment changed from 2015/16 to 2025/26, and has the gap between disadvantaged and other students closed? | Time-series description, interrupted linear trend |
| RQ2 | Which subjects are growing or shrinking, and how much did grading shift during the pandemic? (spotlight: Geography & History) | Growth rates, index numbers, grade-distribution comparison |
| RQ3 | How large are attainment gaps by student characteristic (prior attainment, disadvantage, sex, ethnicity, SEN)? | Population gap analysis in grade units |
| RQ4 | Do regions differ, and is the disadvantage gap the same everywhere? | Regional comparison, dumbbell analysis |
| RQ5 | At institution level, what predicts A level results and value added? | Kruskal–Wallis + post-hoc tests, Spearman correlation, weighted OLS regression with robust SEs, k-means clustering |

Section 8 is an extended visualisation gallery: heatmaps, small multiples, stacked distributions, violin plots, a correlation matrix, a caterpillar plot of confidence intervals, a quadrant chart, a pair plot and interactive Plotly charts.

### Key terms
* **APS per entry** – average point score per A level entry. A* = 60, A = 50, B = 40, C = 30, D = 20, E = 10, so **10 points = one grade**.
* **Disadvantaged** – eligible for free school meals in the last 6 years, or looked after/adopted from care (state-funded students only).
* **Value added (VA)** – progress from GCSE to A level compared with students nationally who had similar GCSE results. 0 = average; +0.1 ≈ one tenth of a grade better per entry.
* **DfE codes**: `z` not applicable, `x` unavailable, `c` suppressed (confidential). All are treated as missing.
""")

md("## 2. Setup")
code(r"""
import warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.ticker as mtick
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
warnings.filterwarnings('ignore')
pd.set_option('display.width', 160, 'display.max_columns', 30)

DATA = '../data/raw/data/'          # unzip the DfE release into data/raw/
OUT  = 'outputs/'                    # charts and tables are saved here
import os; os.makedirs(OUT, exist_ok=True)

# ---- Consistent chart style (validated colour-blind-safe palette) ----
PAL = dict(blue='#257de0', orange='#f47230', aqua='#00b894', yellow='#f2a600',
           magenta='#ee7fac', green='#008a17', violet='#6a4ce2', red='#ec4647',
           grey='#9c9c9c', ink='#191919', ink2='#666666', grid='#e7e7e7')
plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 160, 'figure.facecolor': 'white',
    'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': PAL['ink2'], 'axes.titleweight': 'bold',
    'axes.titlesize': 13, 'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': PAL['grid'], 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'xtick.color': PAL['ink2'], 'ytick.color': PAL['ink2'], 'lines.linewidth': 2,
    'font.family': 'DejaVu Sans', 'legend.frameon': False})

def num(s):
    '''Convert a DfE column to numbers: strip thousands commas, turn z/x/c into NaN.'''
    return pd.to_numeric(s.astype(str).str.replace(',', '', regex=False), errors='coerce')

def save(fig, name):
    fig.savefig(OUT + name + '.png', bbox_inches='tight'); plt.show()

GRADE = lambda p: ['E','D','C','B','A','A*'][min(5, max(0, int(round(p/10))-1))] if pd.notna(p) else ''
""")

# ---------------- RQ1 -----------------
md(r"""
## 3. RQ1 — A decade of A level results and the disadvantage gap

**Data:** `aggregated_attainment_timeseries_201626_api.csv` (national, 2015/16–2025/26).

Context matters here: in **2019/20** and **2020/21** exams were cancelled and grades were awarded by centres
(CAGs/TAGs); **2021/22** was a planned transition year. These are flagged as a *pandemic period* rather than
treated as ordinary observations.
""")
code(r"""
ts = pd.read_csv(DATA + 'aggregated_attainment_timeseries_201626_api.csv', dtype=str)
ts = ts[ts.exam_cohort == 'A level'].copy()
ts['year'] = ts.time_period.str[:4].astype(int) + 1          # 201516 -> 2016 (exam summer)
ts['students'] = num(ts.student_count); ts['aps'] = num(ts.aps_per_entry)
rq1 = ts.pivot_table(index='year', columns='breakdown', values='aps')
rq1['gap'] = rq1['Not disadvantaged'] - rq1['Disadvantaged']
rq1['pandemic'] = rq1.index.isin([2020, 2021, 2022])
rq1.round(2)
""")
code(r"""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={'width_ratios': [1.6, 1]})
for ax in (a1, a2): ax.axvspan(2019.5, 2022.5, color='#f3f3f3', zorder=0)
series = [('All students', PAL['blue']), ('Not disadvantaged', PAL['aqua']), ('Disadvantaged', PAL['orange'])]
for col, colr in series:
    s = rq1[col].dropna(); a1.plot(s.index, s.values, marker='o', ms=4, color=colr)
    a1.text(s.index[-1] + 0.15, s.values[-1], col, va='center', fontsize=9, color=PAL['ink'])
a1.set_title('Average A level points per entry, England'); a1.set_ylabel('APS per entry (10 pts = 1 grade)')
a1.text(2021, a1.get_ylim()[0] + 0.4, 'Exams cancelled /\ntransition years', ha='center', fontsize=8, color=PAL['ink2'])
a1.set_xlim(2015.5, 2028.3); a1.set_xticks(range(2016, 2027, 2))
g = rq1['gap'].dropna()
a2.bar(g.index, g.values, color=[PAL['grey'] if p else PAL['orange'] for p in rq1.loc[g.index, 'pandemic']], width=0.65)
for x, y in g.items(): a2.text(x, y + 0.05, f'{y:.1f}', ha='center', fontsize=8, color=PAL['ink'])
a2.set_title('Disadvantage gap (points)'); a2.set_ylim(0, 6)
fig.tight_layout(); save(fig, 'rq1_trend_and_gap')
""")
md(r"""
**Interrupted trend model.** To test whether results returned to their pre-pandemic path we fit
`APS ~ year + pandemic` on the 10 years with disadvantage data and on all students. With so few points
this is descriptive evidence, not proof, so effect sizes matter more than p-values.
""")
code(r"""
d = rq1.reset_index().rename(columns={'All students': 'all_students', 'year': 'yr'})
d['t'] = d.yr - 2016; d['pandemic'] = d.pandemic.astype(int)
m_all = smf.ols('all_students ~ t + pandemic', data=d).fit()
m_gap = smf.ols('gap ~ t + pandemic', data=d.dropna(subset=['gap'])).fit()
print(m_all.summary().tables[1]); print(); print(m_gap.summary().tables[1])
first, last = rq1.gap.dropna().iloc[0], rq1.gap.iloc[-1]
print(f"\nGap 2018: {first:.2f} pts  ->  2026: {last:.2f} pts  (change {last-first:+.2f} pts = {(last-first)/10:+.2f} grades)")
print(f"Pandemic years lifted the all-student APS by about {m_all.params['pandemic']:.1f} points ({m_all.params['pandemic']/10:.2f} grades).")
""")
md(r"""
**RQ1 findings (see printed numbers above).**
* Centre-assessed grading in 2020–2022 lifted average APS by about **5.7 points (over half a grade)** above the underlying trend
  (p < 0.001). Results fell back when exams returned in 2023 and have since risen slowly, from 35.3 to 36.2.
* The disadvantage gap has stayed at **4.3–5.1 points, or about half a grade per entry**. It has narrowed every year since 2022,
  from 5.09 to 4.34. That is its lowest level outside the pandemic years, but the linear trend across 2018–2026 is not
  statistically significant (−0.04 points a year, p = 0.40). Disadvantaged students still average about a C+ against a B for their peers.
""")

# ---------------- RQ2 -----------------
md(r"""
## 4. RQ2 — Subject trends, with a spotlight on Geography and History

**Data:** `alevel_timeseries_subject_entries_results.csv` (England, 1995/96–2025/26, all students).
""")
code(r"""
sub = pd.read_csv(DATA + 'alevel_timeseries_subject_entries_results.csv', dtype=str)
sub = sub[sub.characteristic_value == 'All students'].copy()
sub['year'] = sub.time_period.str[:4].astype(int) + 1
sub['entries'] = num(sub.entry_count); sub['astar_a'] = num(sub.perc_astar_a_grade_achieved)
sub = sub[~sub.subject_name.str.startswith(('Total', 'STEM', 'Other'))]

# 10-year change in entries and compound annual growth rate (CAGR)
e = sub.pivot_table(index='subject_name', columns='year', values='entries')
growth = pd.DataFrame({'entries_2016': e[2016], 'entries_2026': e[2026]}).dropna()
growth = growth[growth.entries_2016 >= 3000]                      # mainstream subjects only
growth['pct_chg'] = 100 * (growth.entries_2026 / growth.entries_2016 - 1)
growth['cagr'] = 100 * ((growth.entries_2026 / growth.entries_2016) ** (1/10) - 1)
growth = growth.sort_values('pct_chg')
growth.round(1)
""")
code(r"""
fig, ax = plt.subplots(figsize=(9, 8))
cols = [PAL['violet'] if s in ('Geography', 'History') else (PAL['blue'] if v > 0 else PAL['orange'])
        for s, v in growth.pct_chg.items()]
ax.barh(growth.index, growth.pct_chg, color=cols, height=0.7)
ax.axvline(0, color='#c2c2c2', lw=1)
for i, (s, v) in enumerate(growth.pct_chg.items()):
    ax.text(v + (1.5 if v >= 0 else -1.5), i, f'{v:+.0f}%', va='center', ha='left' if v >= 0 else 'right', fontsize=8)
ax.set_title('Change in A level entries, 2016 → 2026'); ax.set_xlabel('% change in entries')
ax.xaxis.set_major_formatter(mtick.PercentFormatter()); ax.grid(axis='y', visible=False)
ax.set_xlim(growth.pct_chg.min() - 15, growth.pct_chg.max() + 15)
fig.tight_layout(); save(fig, 'rq2_entry_growth')
""")
md(r"""
**Grade inflation index.** For each subject, the share of A*/A grades is indexed to its own 2019 value
(last pre-pandemic exam year = 100). This removes the fact that subjects start at different levels.
""")
code(r"""
aa = sub.pivot_table(index='year', columns='subject_name', values='astar_a')
focus = ['Geography', 'History', 'Maths', 'Psychology', 'Sociology', 'Economics']
idx = (aa[focus] / aa.loc[2019, focus] * 100).loc[2010:]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
for ax in (a1, a2): ax.axvspan(2019.5, 2022.5, color='#f3f3f3', zorder=0)
for s, c in zip(['Geography', 'History'], [PAL['blue'], PAL['orange']]):
    a1.plot(aa.loc[2000:, s].index, aa.loc[2000:, s], color=c, marker='o', ms=3, label=s)
a1.legend(fontsize=9, loc='upper left')
a1.set_title('Geography and History: % of entries graded A*/A'); a1.yaxis.set_major_formatter(mtick.PercentFormatter())
colours = [PAL['blue'], PAL['orange'], PAL['aqua'], PAL['violet'], PAL['magenta'], PAL['green']]
for s, c in zip(focus, colours): a2.plot(idx.index, idx[s], color=c, label=s)
a2.axhline(100, color='#c2c2c2', lw=1); a2.legend(fontsize=8, ncol=2)
a2.set_title('A*/A share indexed to 2019 = 100')
fig.tight_layout(); save(fig, 'rq2_grade_index')
print('A*/A share (%):'); print(aa.loc[[2016, 2019, 2021, 2023, 2026], focus].round(1))
""")
code(r"""
# Geography & History: has the full grade distribution returned to pre-pandemic shape?
cum = ['perc_astar_grade_achieved','perc_astar_a_grade_achieved','perc_astar_b_grade_achieved',
       'perc_astar_c_grade_achieved','perc_astar_d_grade_achieved','perc_astar_e_grade_achieved']
def dist(subject, year):
    r = sub[(sub.subject_name == subject) & (sub.year == year)].iloc[0]
    c = np.array([num(pd.Series([r[k]]))[0] for k in cum]); return np.diff(np.r_[0, c, 100])  # A*,A,B,C,D,E,U
labels = ['A*','A','B','C','D','E','U']
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, s in zip(axes, ['Geography', 'History']):
    x = np.arange(7); wdt = 0.26
    for k, (yr, c) in enumerate(zip([2019, 2021, 2026], [PAL['grey'], PAL['orange'], PAL['blue']])):
        ax.bar(x + (k-1)*wdt, dist(s, yr), wdt*0.92, color=c, label=str(yr))
    ax.set_xticks(x, labels); ax.set_title(f'{s}: grade distribution'); ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.grid(axis='x', visible=False)
axes[0].legend(); fig.tight_layout(); save(fig, 'rq2_geo_hist_distribution')
# Chi-square-style comparison is not valid on percentages of a population; use total variation distance instead
for s in ['Geography', 'History']:
    tvd = 0.5 * np.abs(dist(s, 2026) - dist(s, 2019)).sum()
    print(f'{s}: total variation distance 2019 vs 2026 = {tvd:.1f} percentage points of students in a different grade')
""")
md(r"""
**RQ2 findings.**
* **Computer science entries have more than tripled (+243%)**. Business studies (+69%), Politics (+67%), Economics (+65%) and Law (+52%)
  have also grown fast. English language & literature, Drama, English language, Religious studies and German have each lost about 40%.
* **History is down 12%** (48,360 → 42,515 entries), although it recovered from 40,384 in 2025. **Geography is down 5%** (32,869 → 31,099).
  Both are losing ground to the social sciences.
* A*/A grades peaked in 2021 in every subject (Geography 41%, History 43%) and fell back in 2023. In 2026 Geography (24.9%) is almost back
  to 2019 (24.2%), and History (25.2% vs 23.4%) is a little above. Only 1.8% of Geography students and 4.6% of History students would sit
  in a different grade band compared with 2019 (total variation distance). Psychology shows the largest lasting rise (index ≈ 120).
""")

# ---------------- RQ3 -----------------
md(r"""
## 5. RQ3 — Attainment gaps by student characteristic (2025/26)

**Data:** `aggregated_attainment_by_characteristic_region_202126_api.csv`, national rows.

> **Statistical note.** These figures cover the *whole population* of students in England, not a sample, so classical
> significance tests (t-tests, p-values) are not meaningful — every difference is "real". The useful question is whether a
> gap is **large enough to matter**. Gaps are therefore expressed in **grade units** (points ÷ 10), and groups with
> fewer than 100 students are dropped because their averages are unstable.
""")
code(r"""
ch = pd.read_csv(DATA + 'aggregated_attainment_by_characteristic_region_202126_api.csv', dtype=str)
nat = ch[(ch.geographic_level == 'National') & (ch.time_period == '202526') & (ch.exam_cohort == 'A level')].copy()
nat['n'] = num(nat.aps_per_entry_student_count); nat['aps'] = num(nat.aps_per_entry); nat['aab'] = num(nat.aab_percent)
nat = nat[(nat.n >= 100) & ~nat.breakdown.str.contains('Unknown')]
keep = {
 'Prior Attainment': ['Priors 0 to < 4', 'Priors 4 to < 7', 'Priors 7+'],
 'Disadvantage': ['Disadvantaged', 'Not disadvantaged'],
 'FSM': ['Eligible for FSM', 'Not eligible for FSM'],
 'Sex': ['Female', 'Male'],
 'SEN Provision': ['No SEN provision', 'SEN support / SEN without an EHC plan - Total', 'Education, health and care plan - Total'],
 'First Language': ['English language', 'Other than English language'],
 'Ethnicity': ['Asian / Asian British - Total', 'Black / African / Caribbean / Black British - Total',
               'Mixed / Multiple ethnic groups - Total', 'White - Total', 'Other ethnic group - Total'],
}
rows = pd.concat([nat[(nat.breakdown_topic == k) & nat.breakdown.isin(v)] for k, v in keep.items()])
rows['label'] = rows.breakdown.str.replace(' - Total', '').str.replace(' / Black British', '').str.replace(' / Asian British', '') \
    .str.replace('SEN support / SEN without an EHC plan', 'SEN support').str.replace('Education, health and care plan', 'EHC plan') \
    .str.replace('Black / African / Caribbean', 'Black').str.replace('Mixed / Multiple ethnic groups', 'Mixed')
overall = nat[nat.breakdown == 'All students'].aps.iloc[0]
rows['gap_grades'] = (rows.aps - overall) / 10
# Range within each characteristic = size of that characteristic's gap
rng = rows.groupby('breakdown_topic').aps.agg(lambda s: (s.max() - s.min()) / 10).sort_values(ascending=False)
print(f'National mean APS (all students) = {overall:.2f}  ({GRADE(overall)})'); print('\nGap between highest and lowest group, in grades:'); print(rng.round(2))
rows[['breakdown_topic', 'label', 'n', 'aps', 'aab', 'gap_grades']].round(2)
""")
code(r"""
order = rng.index.tolist()
fig, ax = plt.subplots(figsize=(10, 7.5)); y = 0; ticks = []; tlabels = []
for topic in order:
    grp = rows[rows.breakdown_topic == topic].sort_values('aps')
    ax.axhspan(y - 0.5, y + len(grp) - 0.5, color='#f6f6f6', zorder=0)
    for _, r in grp.iterrows():
        ax.scatter(r.aps, y, s=55, color=PAL['blue'], zorder=3, edgecolor='white', lw=1.5)
        ax.text(r.aps + 0.35, y, f"{r.label}  ({r.aps:.1f})", va='center', fontsize=8)
        y += 1
    ticks.append(y - (len(grp)+1)/2); tlabels.append(f"{topic}\n(range {rng[topic]:.2f} grades)"); y += 0.8
ax.axvline(overall, color=PAL['orange'], lw=1.2, ls='--'); ax.text(overall, y - 0.3, f' England {overall:.1f}', color=PAL['orange'], fontsize=8)
ax.set_yticks(ticks, tlabels, fontsize=8.5); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
ax.set_xlabel('APS per A level entry, 2025/26'); ax.set_xlim(18, 54)
ax.set_title('Attainment gaps by student characteristic (sorted by size of gap)')
fig.tight_layout(); save(fig, 'rq3_characteristic_gaps')
""")
md(r"""
**RQ3 findings.**
* **Prior attainment (GCSE results) outweighs everything else.** Students with the highest GCSE results score **2.6 grades per entry** above
  those with the lowest (46.2 vs 20.1 points). This is why value-added measures matter when comparing institutions.
* Among background characteristics, **FSM eligibility (0.52 grades)** and **disadvantage (0.43)** have the largest gaps, followed by **ethnicity (0.34)**,
  where Black students have the lowest broad-group average (32.1). SEN (0.15), first language (0.10) and sex (0.06) gaps are small.
* Girls have a slightly higher APS (36.5 vs 35.8), but boys are more likely to achieve AAB or better (28.0% vs 26.5%).
  Boys' results are more spread out, with more of them at the top and at the bottom.
""")

# ---------------- RQ4 -----------------
md(r"""
## 6. RQ4 — Regional variation and the "London effect"

**Data:** regional rows from the same file, state-funded students, 2021/22–2025/26.
""")
code(r"""
reg = ch[(ch.geographic_level == 'Regional') & (ch.exam_cohort == 'A level') & ch.breakdown_topic.isin(['Disadvantage', 'All Students'])].copy()
reg['aps'] = num(reg.aps_per_entry); reg['n'] = num(reg.aps_per_entry_student_count); reg['year'] = reg.time_period.str[:4].astype(int) + 1
r26 = reg[reg.year == 2026].pivot_table(index='region_name', columns='breakdown', values='aps')
r26['gap'] = r26['Not disadvantaged'] - r26['Disadvantaged']
r26['pct_disadv'] = 100 * reg[(reg.year == 2026) & (reg.breakdown == 'Disadvantaged')].set_index('region_name').n / \
                     reg[(reg.year == 2026) & (reg.breakdown == 'All state-funded students')].set_index('region_name').n
r26 = r26.sort_values('Disadvantaged'); r26.round(2)
""")
code(r"""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={'width_ratios': [1.5, 1]})
yy = np.arange(len(r26))
a1.hlines(yy, r26['Disadvantaged'], r26['Not disadvantaged'], color='#d0d0d0', lw=3)
a1.scatter(r26['Disadvantaged'], yy, color=PAL['orange'], s=60, zorder=3, label='Disadvantaged', edgecolor='white')
a1.scatter(r26['Not disadvantaged'], yy, color=PAL['aqua'], s=60, zorder=3, label='Not disadvantaged', edgecolor='white')
for i, (rn, r) in enumerate(r26.iterrows()): a1.text(r['Not disadvantaged'] + 0.2, i, f"gap {r.gap:.1f}", va='center', fontsize=8, color=PAL['ink2'])
a1.set_yticks(yy, r26.index); a1.grid(axis='y', visible=False); a1.legend(loc='lower right', fontsize=8)
a1.set_title('A level APS by region and disadvantage, 2025/26'); a1.set_xlabel('APS per entry'); a1.set_xlim(29, 39.5)
a2.scatter(r26.pct_disadv, r26.gap, color=PAL['blue'], s=60, edgecolor='white')
for rn, r in r26.iterrows():
    off = (4, -11) if rn == 'Yorkshire and The Humber' else (4, 4)
    a2.annotate(rn.replace(' and The ', ' & '), (r.pct_disadv, r.gap), xytext=off, textcoords='offset points', fontsize=7.5)
rho, p = stats.spearmanr(r26.pct_disadv, r26.gap)
a2.set_title(f'More disadvantage, smaller gap?  (Spearman ρ = {rho:.2f})'); a2.set_xlabel('% of A level students disadvantaged'); a2.set_ylabel('Gap (points)')
fig.tight_layout(); save(fig, 'rq4_regions')
print(f'Spearman rho between regional % disadvantaged and gap = {rho:.2f} (p = {p:.3f}, n = 9 regions)')
""")
md(r"""
**RQ4 findings.**
* **London's disadvantaged students (32.9) outscore disadvantaged students in every other region**, even though London has by far the largest
  share of disadvantaged A level students (21%). Its gap (4.5) is mid-table because its other students also score highest (37.4).
* The **South East (6.1 points) and East of England (5.5)** have the widest gaps. Disadvantaged students are under 10% of students there,
  and they score no better than disadvantaged students in the East Midlands.
* Across the nine regions, a higher share of disadvantaged students goes with a smaller gap (Spearman ρ = −0.58). With only nine regions,
  p = 0.10, so this is suggestive only.
""")

# ---------------- RQ5 -----------------
md(r"""
## 7. RQ5 — What predicts results at institution level? (2024/25)

**Data:** `institution_performance_202225_API.csv` (latest final year 2024/25, A level cohort) joined to `institution_information_202225_API.csv`
on the school URN.

**Steps**
1. Build one row per school/college with A level APS, value added, AAB %, cohort size and % disadvantaged.
2. Group the 19 establishment types into six interpretable **sectors**.
3. Compare sectors (Kruskal–Wallis, because APS is not normal within groups, plus Holm-corrected pairwise Mann–Whitney tests).
4. Correlate attainment and value added with % disadvantaged (Spearman).
5. Fit **weighted least squares** regressions (weights = cohort size, HC3 robust SEs) for APS and for value added.
6. Explore natural groupings of institutions with **k-means clustering**.
""")
code(r"""
p = pd.read_csv(DATA + 'institution_performance_202225_API.csv', dtype=str)
p = p[(p.time_period == '202425') & (p.exam_cohort == 'A level')]
counts = p.pivot_table(index='school_urn', columns='disadvantage_status', values='aps_per_entry_student_count', aggfunc='first')
inst = p[p.disadvantage_status == 'Total'].set_index('school_urn')[
    ['school_name', 'la_name', 'aps_per_entry_student_count', 'aps_per_entry', 'value_added', 'value_added_lower_ci',
     'value_added_upper_ci', 'progress_banding', 'aab_percent']].copy()
for c in inst.columns[2:]:
    if c != 'progress_banding': inst[c] = num(inst[c])
inst = inst.rename(columns={'aps_per_entry_student_count': 'cohort', 'aps_per_entry': 'aps', 'value_added': 'va', 'aab_percent': 'aab'})
inst['pct_dis'] = 100 * num(counts['Disadvantaged']) / inst.cohort
info = pd.read_csv(DATA + 'institution_information_202225_API.csv', dtype=str).set_index('school_urn')
inst = inst.join(info[['establishment_type', 'region_name', 'rurality_name', 'admissions_policy', 'sex_policy', 'religious_denomination']])

def sector(r):
    t = r.establishment_type
    if t == 'Independent School': return 'Independent'
    if t in ('General Further Education College', 'Agriculture and Horticulture College', 'Art, Design and Performing Arts College', 'Specialist Designated College'): return 'FE college'
    if t in ('Sixth Form College', 'Academy 16-19 Converter', 'Free School - 16-19', 'Academy Sponsor Led 16-19', 'Sixth form centre/Consortium'): return 'Sixth form college'
    if t in ('UTC', 'Studio School'): return 'UTC / studio'
    if r.admissions_policy == 'Selective': return 'Selective (grammar)'
    return 'Comprehensive school'
inst['sector'] = inst.apply(sector, axis=1)
inst['rural'] = inst.rurality_name.str.startswith(('Larger rural', 'Smaller rural')).map({True: 'Rural', False: 'Urban'})
inst['faith'] = (~inst.religious_denomination.isin(['Does not apply', 'None', 'Unknown'])).astype(int)
inst['single_sex'] = inst.sex_policy.isin(['Boys', 'Girls']).astype(int)
inst = inst[inst.aps.notna() & (inst.cohort >= 11)]      # ignore very small cohorts (unstable averages)
inst['log_cohort'] = np.log(inst.cohort)
print(f'{len(inst):,} institutions with an A level result and at least 11 students'); inst.sector.value_counts()
""")
code(r"""
# Descriptive statistics by sector
desc = inst.groupby('sector').agg(n=('aps', 'size'), students=('cohort', 'sum'), median_aps=('aps', 'median'),
        mean_aps=('aps', 'mean'), sd_aps=('aps', 'std'), median_va=('va', 'median'), median_pct_dis=('pct_dis', 'median')).sort_values('median_aps', ascending=False)
desc['median_grade'] = desc.median_aps.map(GRADE); desc.round(2)
""")
code(r"""
order = desc.index.tolist()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
sns.boxplot(data=inst, y='sector', x='aps', order=order, ax=a1, color='#cce3fd', fliersize=0, width=0.55, linewidth=1)
sns.stripplot(data=inst, y='sector', x='aps', order=order, ax=a1, color=PAL['blue'], size=2, alpha=0.35, jitter=0.25)
a1.set_title('A level APS per entry by sector, 2024/25'); a1.set_ylabel(''); a1.set_xlabel('APS per entry')
sns.boxplot(data=inst, y='sector', x='va', order=order, ax=a2, color='#ffd8c2', fliersize=0, width=0.55, linewidth=1)
sns.stripplot(data=inst, y='sector', x='va', order=order, ax=a2, color=PAL['orange'], size=2, alpha=0.35, jitter=0.25)
a2.axvline(0, color=PAL['ink2'], lw=1, ls='--'); a2.set_title('Value added (progress) by sector'); a2.set_ylabel(''); a2.set_yticklabels([]); a2.set_xlabel('Value added (grades per entry)')
fig.tight_layout(); save(fig, 'rq5_sector_boxplots')
""")
md(r"""
### 7.1 Are sector differences statistically significant?
A Shapiro–Wilk test shows APS is not normally distributed within sectors, so we use the non-parametric **Kruskal–Wallis H test**.
Effect size is **epsilon-squared** (ε² ≈ 0.01 small, 0.08 medium, 0.26 large). Pairwise follow-ups use Mann–Whitney U with **Holm correction**
for multiple comparisons.
""")
code(r"""
for s in order:
    x = inst.loc[inst.sector == s, 'aps']
    print(f'{s:22s} Shapiro-Wilk W = {stats.shapiro(x.sample(min(len(x), 500), random_state=1))[0]:.3f}, p = {stats.shapiro(x.sample(min(len(x), 500), random_state=1))[1]:.2g}')
for var in ['aps', 'va']:
    groups = [inst.loc[inst.sector == s, var].dropna() for s in order]
    H, pv = stats.kruskal(*groups); n = sum(len(g) for g in groups); eps2 = (H - len(groups) + 1) / (n - len(groups))
    print(f'\nKruskal–Wallis on {var.upper()}: H = {H:.1f}, p = {pv:.2g}, epsilon² = {eps2:.3f}')
pairs = [(a, b) for i, a in enumerate(order) for b in order[i+1:]]
pv = [stats.mannwhitneyu(inst.loc[inst.sector == a, 'va'].dropna(), inst.loc[inst.sector == b, 'va'].dropna())[1] for a, b in pairs]
rej, padj, _, _ = multipletests(pv, method='holm')
post = pd.DataFrame({'sector A': [a for a, _ in pairs], 'sector B': [b for _, b in pairs], 'p (Holm)': padj, 'significant': rej})
print('\nPairwise Mann–Whitney on value added:'); post.round(4)
""")
md("### 7.2 Does disadvantage predict results — and progress?")
code(r"""
sf = inst[inst.sector != 'Independent'].dropna(subset=['pct_dis', 'va']).copy()
excluded = inst[(inst.sector != 'Independent') & inst.pct_dis.isna()]
print(f'State-funded institutions with published disadvantage counts: {len(sf):,}; suppressed (excluded): {len(excluded):,}')
print(f'  median cohort analysed {sf.cohort.median():.0f} vs excluded {excluded.cohort.median():.0f}; median APS {sf.aps.median():.1f} vs {excluded.aps.median():.1f}')
for v in ['aps', 'va', 'aab']:
    r, pv = stats.spearmanr(sf.pct_dis, sf[v], nan_policy='omit'); print(f'Spearman rho(% disadvantaged, {v}) = {r:+.2f}  (p = {pv:.2g})')

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
for ax, v, lab, c in [(a1, 'aps', 'APS per entry', PAL['blue']), (a2, 'va', 'Value added', PAL['orange'])]:
    ax.scatter(sf.pct_dis, sf[v], s=np.clip(sf.cohort / 8, 4, 80), color=c, alpha=0.35, edgecolor='white', lw=0.4)
    lw_ = sm_lowess = __import__('statsmodels.api', fromlist=['nonparametric']).nonparametric.lowess(sf[v], sf.pct_dis, frac=0.4)
    ax.plot(lw_[:, 0], lw_[:, 1], color=PAL['ink'], lw=2)
    r = stats.spearmanr(sf.pct_dis, sf[v])[0]
    ax.set_title(f'{lab} vs % disadvantaged  (ρ = {r:+.2f})'); ax.set_xlabel('% of A level cohort disadvantaged'); ax.set_ylabel(lab)
a2.axhline(0, color=PAL['ink2'], lw=1, ls='--')
fig.text(0.5, -0.02, 'Each dot is a state-funded school or college; dot size = A level cohort; black line = LOWESS smoother', ha='center', fontsize=8, color=PAL['ink2'])
fig.tight_layout(); save(fig, 'rq5_disadvantage_scatter')
""")
md(r"""
### 7.3 Multiple regression

Two weighted least-squares models on state-funded institutions (weights = A level cohort so large colleges count more; HC3 robust standard errors
to handle heteroscedasticity):

* **Model A:** `APS ~ % disadvantaged + sector + region + rural + log(cohort) + faith + single-sex`
* **Model B:** the same predictors for **value added**.

Reference categories: Comprehensive school, London, Rural.
""")
code(r"""
f = "{y} ~ pct_dis + C(sector, Treatment('Comprehensive school')) + C(region_name, Treatment('London')) + C(rural) + log_cohort + faith + single_sex"
mA = smf.wls(f.format(y='aps'), data=sf, weights=sf.cohort).fit(cov_type='HC3')
mB = smf.wls(f.format(y='va'), data=sf, weights=sf.cohort).fit(cov_type='HC3')
def tidy(m):
    t = pd.DataFrame({'coef': m.params, 'ci_low': m.conf_int()[0], 'ci_high': m.conf_int()[1], 'p': m.pvalues})
    t.index = t.index.str.replace(r"C\((\w+)(, Treatment\('.*?'\))?\)\[T\.", '', regex=True).str.replace(']', '')
    return t
res = tidy(mA).join(tidy(mB), lsuffix='_APS', rsuffix='_VA')
print(f"Model A (APS): R² = {mA.rsquared:.3f}, adj R² = {mA.rsquared_adj:.3f}, n = {int(mA.nobs)}")
print(f"Model B (VA):  R² = {mB.rsquared:.3f}, adj R² = {mB.rsquared_adj:.3f}, n = {int(mB.nobs)}")
res.round(3)
""")
code(r"""
# Multicollinearity check (VIF) on the numeric design matrix of model A
X = pd.DataFrame(mA.model.exog, columns=mA.model.exog_names)
vif = pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])], index=X.columns[1:])
print('Max VIF =', round(vif.max(), 2), '(values under 5 indicate no problematic collinearity)')
# Residual diagnostics
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
axs[0].scatter(mA.fittedvalues, mA.resid, s=6, alpha=0.4, color=PAL['blue']); axs[0].axhline(0, color=PAL['ink2'])
axs[0].set_title('Residuals vs fitted (Model A)'); axs[0].set_xlabel('Fitted APS'); axs[0].set_ylabel('Residual')
stats.probplot(mA.resid, dist='norm', plot=axs[1]); axs[1].get_lines()[0].set(color=PAL['blue'], markersize=2, alpha=0.5)
axs[1].get_lines()[1].set(color=PAL['orange']); axs[1].set_title('Normal Q–Q of residuals')
axs[2].hist(mA.resid, bins=50, color=PAL['blue'], alpha=0.8); axs[2].set_title('Residual distribution')
fig.tight_layout(); save(fig, 'rq5_diagnostics')
""")
code(r"""
# Coefficient plot: the same predictors, two outcomes
show = [i for i in res.index if i != 'Intercept']
fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True)
for ax, sfx, title, c in [(axes[0], 'APS', 'Model A: effect on APS (points)', PAL['blue']), (axes[1], 'VA', 'Model B: effect on value added', PAL['orange'])]:
    r = res.loc[show]; yy = np.arange(len(r))
    ax.hlines(yy, r[f'ci_low_{sfx}'], r[f'ci_high_{sfx}'], color=c, lw=2, alpha=0.6)
    ax.scatter(r[f'coef_{sfx}'], yy, color=[c if p < 0.05 else 'white' for p in r[f'p_{sfx}']], edgecolor=c, s=40, zorder=3)
    ax.axvline(0, color=PAL['ink2'], lw=1); ax.set_title(title); ax.grid(axis='y', visible=False)
axes[0].set_yticks(yy, [s.replace('pct_dis', '% disadvantaged (per 1 pt)').replace('log_cohort', 'Log cohort size').replace('faith', 'Faith school').replace('single_sex', 'Single-sex school').replace('Urban', 'Urban (vs rural)') for s in show], fontsize=8.5)
axes[0].invert_yaxis()
fig.text(0.5, -0.01, 'Filled dots: p < 0.05 (HC3 robust). Lines: 95% confidence intervals. Reference: Comprehensive school, London, Rural.', ha='center', fontsize=8, color=PAL['ink2'])
fig.tight_layout(); save(fig, 'rq5_coefficients')
""")
md(r"""
### 7.4 Clustering institutions (unsupervised learning)
K-means on four standardised features — APS, value added, % disadvantaged and log cohort size. *k* is chosen by the silhouette score.
""")
code(r"""
feats = ['aps', 'va', 'pct_dis', 'log_cohort']
Z = StandardScaler().fit_transform(sf[feats])
sil = {k: silhouette_score(Z, KMeans(k, n_init=20, random_state=42).fit_predict(Z)) for k in range(2, 8)}
print('Silhouette by k:', {k: round(v, 3) for k, v in sil.items()})
k = 4   # chosen for interpretability; k=2 scores higher but only splits high vs low attainment
km = KMeans(k, n_init=50, random_state=42).fit(Z); sf['cluster'] = km.labels_
prof = sf.groupby('cluster')[feats + ['cohort']].median().round(2); prof['n'] = sf.cluster.value_counts()
# Name clusters by their profile
def name(r):
    hi_dis = r.pct_dis > sf.pct_dis.median(); hi_va = r.va > 0
    if r.aps > sf.aps.quantile(0.7): return 'High attainment, low disadvantage'
    if hi_dis and hi_va: return 'Beating the odds'
    if hi_dis: return 'High disadvantage, below-average progress'
    return 'Mid attainment, low disadvantage'
prof['profile'] = prof.apply(name, axis=1); sf['profile'] = sf.cluster.map(prof.profile); prof
""")
code(r"""
fig, ax = plt.subplots(figsize=(10, 6))
cl_cols = {'High attainment, low disadvantage': PAL['blue'], 'Mid attainment, low disadvantage': '#c2c2c2',
           'Beating the odds': PAL['aqua'], 'High disadvantage, below-average progress': PAL['orange']}
for prf, g in sf.groupby('profile'):
    ax.scatter(g.pct_dis, g.va, s=np.clip(g.cohort / 8, 5, 80), color=cl_cols[prf], alpha=0.55, edgecolor='white', lw=0.4, label=f'{prf} (n={len(g)})')
ax.axhline(0, color=PAL['ink2'], lw=1, ls='--'); ax.legend(fontsize=8, loc='lower right')
ax.set_xlabel('% of A level cohort disadvantaged'); ax.set_ylabel('Value added'); ax.set_title('Four types of sixth form (k-means clusters)')
fig.tight_layout(); save(fig, 'rq5_clusters')
top = sf[sf.profile == 'Beating the odds'].sort_values('va', ascending=False).head(10)[['school_name', 'la_name', 'sector', 'cohort', 'pct_dis', 'aps', 'va']]
print('Ten "beating the odds" institutions with the highest value added:'); top.round(1)
""")
md(r"""
**RQ5 findings.**
* **Sector differences in raw results are large.** Grammar schools have a median of 40.8 and independent schools 40.0, against 32.3 for
  comprehensive school sixth forms and 27.6 for FE colleges (Kruskal–Wallis ε² = 0.31). For **value added** the effect roughly halves
  (ε² = 0.14), so much of the raw gap reflects intake. Grammar schools add about the same as sixth-form colleges (Holm p = 0.67).
  Independent schools have the highest median value added (+0.18), and FE colleges the lowest (−0.37).
* **% disadvantaged correlates moderately with APS (ρ = −0.45) and only weakly with value added (ρ = −0.28).** Holding sector, region, rurality,
  size, faith and single-sex status constant, every 10 percentage points more disadvantaged students goes with about **1.7 points lower APS**
  but only **0.05 lower value added**.
* The LOWESS curves show the relationship is **not linear**. APS falls steeply until about 20–25% disadvantaged and then levels off.
  Value added dips and then *recovers* in the most disadvantaged sixth forms, many of them in London. A straight-line term therefore
  simplifies the real pattern (see Extensions).
* Model A (APS) explains **49%** of the variance between institutions; Model B (value added) explains **28%**. Results can be largely predicted
  from intake and context, but progress cannot.
* **The London effect holds after controls:** every other region except the North West and South West has significantly lower value added than London.
  Larger cohorts do better on both outcomes. Single-sex schools have higher APS (+2.2) but no higher value added. Faith status makes no difference.
* Silhouette scores are modest (0.25–0.33), so the clusters overlap. Even so, k-means picks out **192 "beating the odds" sixth forms**
  with a median of 36% disadvantaged students and average-or-better value added. Most are comprehensive schools, and 63% are in London (121), followed by the West Midlands (31). These are the
  institutions most worth studying for practice that other schools could adopt.
""")

md(r"""
## 8. Extended visualisation gallery

This section adds ten more detailed visualisations. Each one shows something the earlier charts do not:
the full grade distribution, change across the whole subject list, regional change over time, uncertainty in value added,
and interactive views. All charts use the same colour-blind-safe palette and are saved to `outputs/`.
""")

md("### 8.1 Heatmap: A*/A share by subject and year (2010–2026)")
code(r"""
subs_h = growth.sort_values('entries_2026', ascending=False).index.tolist()
hm = aa.loc[2010:2026, subs_h].T
fig, ax = plt.subplots(figsize=(14, 9))
sns.heatmap(hm, cmap='Blues', annot=True, fmt='.0f', annot_kws={'fontsize': 7}, linewidths=0.6, linecolor='white',
            cbar_kws={'label': '% of entries graded A*/A', 'shrink': 0.6}, ax=ax)
ax.set_title('A*/A share by subject, 2010–2026 (ordered by 2026 entries; orange lines bracket the centre-assessed years)'); ax.set_xlabel(''); ax.set_ylabel('')
for lbl in ax.get_yticklabels():
    if lbl.get_text() in ('Geography', 'History'): lbl.set_fontweight('bold'); lbl.set_color(PAL['violet'])
ax.axvline(hm.columns.get_loc(2020), color=PAL['orange'], lw=2); ax.axvline(hm.columns.get_loc(2023), color=PAL['orange'], lw=2)
fig.tight_layout(); save(fig, 'v1_heatmap_astar_a')
""")
md("Every subject shows the same dark band in 2020–2022 (the pandemic years). Further maths has by far the highest A*/A share (about 60%), followed by German, French and Maths. Geography and History sit in the middle at about 25%. Blank cells are years where the subject was recorded under a different name.")

md("### 8.2 Small multiples: thirty years of entries for twelve subjects")
code(r"""
pick12 = ['Geography', 'History', 'Psychology', 'Sociology', 'Economics', 'Business studies', 'Government and politics',
          'Computer science', 'Maths', 'Biology', 'English literature', 'Religious studies']
fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
for ax, s in zip(axes.flat, pick12):
    ser = e.loc[s].dropna() / 1000
    col = PAL['violet'] if s in ('Geography', 'History') else PAL['blue']
    ax.fill_between(ser.index, ser.values, color=col, alpha=0.12); ax.plot(ser.index, ser.values, color=col, lw=1.8)
    ax.axvspan(2019.5, 2022.5, color='#f3f3f3', zorder=0)
    first, last = ser.iloc[0], ser.iloc[-1]
    ax.set_title(f'{s}\n{first:.0f}k → {last:.0f}k', fontsize=10)
    ax.scatter([ser.index[-1]], [last], color=col, s=18, zorder=3); ax.set_ylim(0, ser.max() * 1.15)
for ax in axes[:, 0]: ax.set_ylabel('Entries (thousands)')
fig.suptitle('A level entries, 1996–2026: each panel on its own scale', x=0.01, ha='left', fontweight='bold', fontsize=14)
fig.tight_layout(); save(fig, 'v2_small_multiples_entries')
""")
md("Each panel has its own scale, so the charts compare shapes, not sizes. History peaked in 2015 (49,587 entries) and has fallen since, to 42,515 in 2026. Geography peaked in 1998 (38,832), bottomed out around 2010, recovered to 34,651 in 2023 and has since dipped to 31,099. Computer science and Economics have risen steeply. The Maths and English literature lines start in 2016 because earlier years are recorded under different subject names.")

md("### 8.3 Full grade distribution over time: Geography and History")
code(r"""
grades = ['A*', 'A', 'B', 'C', 'D', 'E', 'U']
def dist_series(subject):
    out = {}
    for yr in range(2010, 2027):
        r = sub[(sub.subject_name == subject) & (sub.year == yr)]
        if len(r) == 0: continue
        c = np.array([num(pd.Series([r.iloc[0][k]]))[0] for k in cum]); c = np.nan_to_num(c, nan=0.0)
        out[yr] = np.diff(np.r_[0, c, 100])
    return pd.DataFrame(out, index=grades).T
shades = sns.color_palette('Blues_r', 7)
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, s in zip(axes, ['Geography', 'History']):
    dsr = dist_series(s)
    ax.stackplot(dsr.index, dsr.T.values, labels=grades, colors=shades, edgecolor='white', linewidth=0.6)
    ax.axvspan(2019.5, 2022.5, color='white', alpha=0.25)
    ax.set_title(f'{s}: share of entries at each grade'); ax.set_xlim(2010, 2026); ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter()); ax.grid(False)
axes[1].legend(title='Grade', bbox_to_anchor=(1.01, 1), loc='upper left')
fig.tight_layout(); save(fig, 'v3_grade_distribution_area')
""")
md("The darkest bands at the bottom (A* and A) swell in 2020–2021 and shrink back from 2023. The light bands at the top (D, E and U) are almost the same size in 2026 as in 2019.")

md("### 8.4 Regional heatmaps: disadvantaged students' results and the gap, 2022–2026")
code(r"""
rg = reg.pivot_table(index='region_name', columns=['breakdown', 'year'], values='aps')
dis_hm = rg['Disadvantaged']; gap_hm = rg['Not disadvantaged'] - rg['Disadvantaged']
order_r = dis_hm[2026].sort_values(ascending=False).index
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(dis_hm.loc[order_r], cmap='Blues', annot=True, fmt='.1f', linewidths=0.6, linecolor='white', ax=a1, cbar_kws={'label': 'APS'})
a1.set_title('Disadvantaged students: APS per entry'); a1.set_xlabel(''); a1.set_ylabel('')
sns.heatmap(gap_hm.loc[order_r], cmap='Oranges', annot=True, fmt='.1f', linewidths=0.6, linecolor='white', ax=a2, cbar_kws={'label': 'gap (points)'})
a2.set_title('Disadvantage gap (points)'); a2.set_xlabel(''); a2.set_ylabel(''); a2.set_yticklabels([])
fig.tight_layout(); save(fig, 'v4_regional_heatmaps')
""")
md("London leads on disadvantaged students' results in every year. The South East and East of England have the widest gaps in every year, so the pattern holds over time rather than being a one-year blip.")

md("### 8.5 Distributions: how results and progress are spread across institutions")
code(r"""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
for lab, g, c in [('State-funded', inst[inst.sector != 'Independent'], PAL['blue']), ('Independent', inst[inst.sector == 'Independent'], PAL['orange'])]:
    sns.histplot(g.aps, bins=40, stat='density', color=c, alpha=0.25, ax=a1, label=f'{lab} (n={len(g)})', edgecolor='white')
    sns.kdeplot(g.aps, color=c, lw=2, ax=a1)
    a1.axvline(g.aps.median(), color=c, ls='--', lw=1.2)
a1.set_title('Distribution of A level APS per entry'); a1.set_xlabel('APS per entry'); a1.legend()
sns.violinplot(data=inst, x='va', y='sector', order=order, ax=a2, color='#cce3fd', inner='quartile', linewidth=1, cut=0)
a2.axvline(0, color=PAL['ink2'], ls='--', lw=1); a2.set_title('Value added by sector (violin = full distribution)'); a2.set_ylabel(''); a2.set_xlabel('Value added')
fig.tight_layout(); save(fig, 'v5_distributions')
print('Skewness of APS: state', round(stats.skew(inst[inst.sector != 'Independent'].aps), 2), '| independent', round(stats.skew(inst[inst.sector == 'Independent'].aps), 2))
""")

md("### 8.6 Correlation matrix (Spearman) of institution measures")
code(r"""
cm = sf[['aps', 'va', 'aab', 'pct_dis', 'log_cohort']].rename(columns={'aps': 'APS', 'va': 'Value added', 'aab': '% AAB+', 'pct_dis': '% disadvantaged', 'log_cohort': 'log cohort'}).corr(method='spearman')
mask = np.triu(np.ones_like(cm, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(7, 5.6))
sns.heatmap(cm, mask=mask, cmap='RdBu_r', vmin=-1, vmax=1, center=0, annot=True, fmt='.2f', linewidths=0.8, linecolor='white', square=True, ax=ax, cbar_kws={'shrink': 0.7})
ax.set_title('Spearman correlations, state-funded institutions')
fig.tight_layout(); save(fig, 'v6_correlation_matrix')
""")
md("APS is strongly linked to both % AAB+ (ρ = 0.81) and value added (ρ = 0.70). % disadvantaged is linked more strongly to APS (−0.45) than to value added (−0.28). Larger sixth forms have fewer disadvantaged students (ρ = −0.50), which is one reason the regression controls for size.")

md("### 8.7 Caterpillar plot: value added with 95% confidence intervals")
code(r"""
cat = inst.dropna(subset=['va', 'value_added_lower_ci', 'value_added_upper_ci']).sort_values('va').reset_index(drop=True)
above = cat.value_added_lower_ci > 0; below = cat.value_added_upper_ci < 0
colr = np.where(above, PAL['blue'], np.where(below, PAL['orange'], '#c9c9c9'))
fig, ax = plt.subplots(figsize=(14, 5))
ax.vlines(cat.index, cat.value_added_lower_ci, cat.value_added_upper_ci, color=colr, lw=0.6, alpha=0.8)
ax.scatter(cat.index, cat.va, s=2, color=PAL['ink'], zorder=3)
ax.axhline(0, color=PAL['ink2'], lw=1)
ax.set_title(f'Value added for {len(cat):,} institutions, ranked: {above.sum()} significantly above average, {below.sum()} significantly below')
ax.set_xlabel('Institutions ranked by value added'); ax.set_ylabel('Value added (95% CI)'); ax.set_xticks([])
fig.tight_layout(); save(fig, 'v7_caterpillar_value_added')
print(f'{(~above & ~below).mean():.0%} of institutions cannot be distinguished from average at 95% confidence.')
""")
md("About 42% of institutions have confidence intervals that cross zero, so they cannot be told apart from average. Small differences in the middle of a league table are mostly noise; only the coloured ends are statistically different from average.")

md("### 8.8 Results vs progress quadrant chart")
code(r"""
fig, ax = plt.subplots(figsize=(11, 7))
ax.scatter(sf.aps, sf.va, s=np.clip(sf.cohort / 8, 4, 80), c=sf.pct_dis, cmap='Blues', alpha=0.75, edgecolor='white', lw=0.4, vmin=0, vmax=50)
mx, my = sf.aps.median(), 0
ax.axvline(mx, color=PAL['ink2'], lw=1, ls='--'); ax.axhline(my, color=PAL['ink2'], lw=1, ls='--')
for (x, y, t, ha) in [(0.02, 0.97, 'Low results, high progress', 'left'), (0.98, 0.97, 'High results, high progress', 'right'),
                      (0.02, 0.03, 'Low results, low progress', 'left'), (0.98, 0.03, 'High results, low progress', 'right')]:
    ax.text(x, y, t, transform=ax.transAxes, ha=ha, va='top' if y > 0.5 else 'bottom', fontsize=10, color=PAL['ink2'], fontweight='bold')
sm_ = plt.cm.ScalarMappable(cmap='Blues', norm=plt.Normalize(0, 50)); fig.colorbar(sm_, ax=ax, label='% disadvantaged', shrink=0.8)
q = pd.crosstab(sf.aps > mx, sf.va > 0); print('Institutions per quadrant (rows: APS above median; cols: VA above 0):'); print(q)
ax.set_xlabel('APS per entry'); ax.set_ylabel('Value added'); ax.set_title('Results vs progress: high results do not always mean high value added')
fig.tight_layout(); save(fig, 'v8_results_vs_progress_quadrants')
""")
md("The top-left quadrant holds 123 institutions with below-median results but above-average progress. Their median share of disadvantaged students (18%) is above the overall median (14%). Raw league tables undervalue these schools.")

md("### 8.9 Pair plot of clustering features")
code(r"""
pp = sf[['aps', 'va', 'pct_dis', 'log_cohort', 'profile']].rename(columns={'aps': 'APS', 'va': 'Value added', 'pct_dis': '% disadvantaged', 'log_cohort': 'log cohort'})
g = sns.pairplot(pp, hue='profile', palette=cl_cols, corner=True, plot_kws={'s': 10, 'alpha': 0.5, 'edgecolor': 'none'}, diag_kws={'common_norm': False}, height=2.3)
g.figure.suptitle('How the four k-means clusters separate on each pair of features', x=0.02, ha='left', fontweight='bold', y=1.02)
g.figure.savefig(OUT + 'v9_pairplot_clusters.png', bbox_inches='tight'); plt.show()
""")

md(r"""
### 8.10 Interactive charts (Plotly)
Hover over any point for details; drag to zoom, double-click to reset, and click legend items to hide or show series.
Each chart appears twice: first as a static image, which shows anywhere including GitHub, then as the interactive version, which needs Jupyter and an internet connection. Both are also saved as standalone HTML files in `outputs/`.
""")
code(r"""
import plotly.express as px, plotly.io as pio
from IPython.display import Image, display
pio.renderers.default = 'notebook_connected'   # interactive in Jupyter (loads plotly.js from the web)
def show_both(fig, name):
    '''Show a static PNG (visible on GitHub and in any viewer), then the interactive chart.'''
    png = fig.to_image(format='png', width=1100, height=fig.layout.height or 500, scale=1.5)
    open(OUT + name + '.png', 'wb').write(png)
    display(Image(png)); fig.show()
fig_i = px.scatter(sf.reset_index(), x='pct_dis', y='va', size='cohort', color='profile', size_max=22, opacity=0.65,
                   color_discrete_map=cl_cols, hover_name='school_name',
                   hover_data={'la_name': True, 'sector': True, 'aps': ':.1f', 'va': ':.2f', 'pct_dis': ':.1f', 'cohort': True, 'profile': False},
                   labels={'pct_dis': '% of A level cohort disadvantaged', 'va': 'Value added', 'profile': 'Cluster', 'la_name': 'Local authority', 'aps': 'APS'},
                   title='Every state-funded sixth form, 2024/25: disadvantage vs value added', template='simple_white', height=600)
fig_i.add_hline(y=0, line_dash='dash', line_color='#888')
fig_i.write_html(OUT + 'interactive_institutions.html', include_plotlyjs='cdn'); show_both(fig_i, 'v10_interactive_institutions')
""")
code(r"""
tl = rq1[['All students', 'Not disadvantaged', 'Disadvantaged']].reset_index().melt(id_vars='year', var_name='Group', value_name='APS').dropna()
fig_t = px.line(tl, x='year', y='APS', color='Group', markers=True, template='simple_white', height=450,
                color_discrete_map={'All students': PAL['blue'], 'Not disadvantaged': PAL['aqua'], 'Disadvantaged': PAL['orange']},
                title='A level APS per entry, England 2016–2026 (hover for values)')
fig_t.add_vrect(x0=2019.5, x1=2022.5, fillcolor='#eeeeee', opacity=0.6, line_width=0, layer='below', annotation_text='pandemic grading', annotation_position='top left')
fig_t.update_layout(hovermode='x unified')
fig_t.write_html(OUT + 'interactive_trend.html', include_plotlyjs='cdn'); show_both(fig_t, 'v11_interactive_trend')
""")

md(r"""
## 9. Limitations
1. **Suppression bias.** DfE suppresses small counts, so % disadvantaged is missing for ~1 in 4 state institutions (mostly small sixth forms).
   The regression sample therefore over-represents larger institutions; the comparison printed in 7.2 quantifies this.
2. **Independent schools** have no disadvantage data and are excluded from the regressions.
3. **Aggregate data → ecological fallacy.** Institution-level relationships do not tell us how individual students would perform.
4. **Pandemic years** use a different grading system; time-series comparisons across 2020–2022 are not like-for-like.
5. **Value added** has wide confidence intervals for small cohorts (see the `value_added_lower_ci/upper_ci` columns).
6. Associations, not causes: the models are observational.

## 10. Extensions (next steps)
* Model the non-linear disadvantage effect with a **spline or piecewise term** (`bs(pct_dis, df=4)` in the formula).
* **Multilevel model** (students nested in institutions nested in local authorities) using `statsmodels.MixedLM`.
* **Panel analysis** of the four years 2021/22–2024/25 in the institution file: which institutions improve consistently?
* **Choropleth map** of local-authority APS and disadvantage gap (join to ONS LA boundaries with `geopandas`).
* **Predictive model** (random forest / gradient boosting) for value added, with SHAP values for interpretation.
* Repeat the analysis for **T levels** and **applied general** qualifications.

## 11. Reproducibility
Download the release from *explore-education-statistics.service.gov.uk → 16 to 19 performance → 2025/26 → Download all data (ZIP)*,
unzip it, set `DATA` in section 2, and run all cells. Python 3.10+, pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, seaborn, plotly.
All charts are saved to `outputs/`.

*Source: Department for Education, 16 to 19 performance 2025/26 (accredited official statistics), Open Government Licence v3.0.*
""")
code(r"""
# Export tidy tables for the dashboard / further use
rq1.to_csv(OUT + 'rq1_timeseries.csv'); growth.to_csv(OUT + 'rq2_subject_growth.csv'); aa.to_csv(OUT + 'rq2_astar_a_by_subject.csv')
rows.to_csv(OUT + 'rq3_characteristic_gaps.csv', index=False); r26.to_csv(OUT + 'rq4_regions_2026.csv'); desc.to_csv(OUT + 'rq5_sector_summary.csv')
res.to_csv(OUT + 'rq5_regression_coefficients.csv'); sf.to_csv(OUT + 'rq5_institutions_state_funded.csv'); inst.to_csv(OUT + 'rq5_institutions_all.csv')
print('Saved:', sorted(os.listdir(OUT)))
""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'A_level_attainment_project.ipynb')
print('notebook written', len(C), 'cells')
