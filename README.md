# Who gets the grades? A data science project on 16–19 attainment in England

**Author:** Bashir Omondi Nuru · **Data:** Department for Education, *16 to 19 performance: 2025/26* (accredited official statistics, Open Government Licence v3.0)

## Summary
Disadvantaged A level students in England score about half a grade lower per entry than their peers: a gap of 4.34 points in 2025/26.
Across 1,533 state-funded schools and colleges, the same predictors explain 49% of the variation in results but only 28% of the variation in
value added. Intake drives raw results far more than it drives progress.

## Research questions
| # | Question | Techniques |
|---|---|---|
| RQ1 | How has A level attainment changed 2016–2026, and has the disadvantage gap closed? | Time series, interrupted OLS trend |
| RQ2 | Which subjects are growing or shrinking, and how did grading shift? (Geography and History spotlight) | CAGR, index numbers, total variation distance |
| RQ3 | How large are gaps by student characteristic? | Population gaps in grade units |
| RQ4 | How do regions differ? | Regional comparison, Spearman correlation |
| RQ5 | What predicts results and value added at institution level? | Kruskal–Wallis, Mann–Whitney (Holm), Spearman, weighted least squares (HC3), k-means |

## Folder structure
```
A_level_attainment_project/
├── README.md
├── requirements.txt
├── notebooks/A_level_attainment_project.ipynb   # full analysis, all charts embedded
├── reports/A_level_attainment_project_report.html  # notebook as a web page
├── src/build_notebook.py                        # script that generates the notebook
├── data/
│   ├── raw/        # put the unzipped DfE release here (data-guidance.txt included)
│   └── processed/  # tidy CSVs used by the dashboard
└── outputs/
    ├── figures/      # 22 PNG charts (incl. static copies of the 2 Plotly charts)
    ├── interactive/  # 2 Plotly HTML charts
    └── tables/       # result tables as CSV
```

## How to reproduce
1. `pip install -r requirements.txt`
2. Download the release from explore-education-statistics.service.gov.uk → *16 to 19 performance* → *2025/26* → *Download all data (ZIP)*.
3. Unzip it into `data/raw/` so that the CSVs sit in `data/raw/data/`.
4. Open `notebooks/A_level_attainment_project.ipynb` and choose **Run All** (about 2 minutes).

The notebook already contains all outputs, so you can read it without running it.

## Visualisations
- **Core analysis (11 charts):** trend and gap; subject growth; grade index; Geography and History grade distributions; characteristic dot plot; regional dumbbell; sector box plots; disadvantage scatter with LOWESS; regression diagnostics; coefficient plot; clusters.
- **Gallery (9 charts + 2 interactive):** A*/A heatmap; small multiples of entries; stacked grade distributions; regional heatmaps; distributions and violins; correlation matrix; value-added caterpillar plot with 95% CIs; results-vs-progress quadrants; cluster pair plot; Plotly scatter and trend (each shown as a static image too, so it displays on GitHub).

## Limitations
Small counts are suppressed by DfE, so about a quarter of state institutions have no disadvantage figure. Independent schools have no
disadvantage data. Grades from 2020–2022 were centre-assessed. All models are observational.
