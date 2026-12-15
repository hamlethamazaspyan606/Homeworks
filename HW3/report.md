# Homework 3 | Survival Analysis

## Findings and retention recommendations

I compared exponential, Weibull, log-normal, log-logistic and generalized gamma AFT models using 1,000 telecom subscribers (274 churn events and 726 right-censored observations). The log-normal model had the lowest training AIC (2,354.89) and BIC (2,448.59); it also avoids the extra shape parameter of generalized gamma. Although Weibull had a slightly higher holdout concordance, I chose log-normal for its fit, simplicity and ability to represent a nonmonotonic churn hazard. Backward likelihood-ratio tests followed by a full-data check retained age, years at the same address, marital status, voice, internet and customer category. Holding other variables constant, an additional ten years of age or address stability multiplies predicted lifetime quantiles by 1.45 or 1.53, respectively. Unmarried status, voice service and internet service multiply them by 0.64, 0.63 and 0.43 relative to their reference categories, indicating shorter modeled lifetimes. E-service, Plus and Total service have time ratios of 2.79, 2.28 and 2.75 relative to Basic service. These are associations, not causal effects. The training-selected model achieved a holdout concordance of 0.730; the final full-data fit requires prospective validation.

Using the course assumptions of AMD 1,300 monthly contribution margin, a 10% nominal annual discount rate and a 24-month horizon, the mean inception CLV is AMD 25,357. I define a valuable segment by its expected remaining discounted contribution, both per active subscriber and in aggregate. Plus service has the highest mean remaining CLV among the four service categories (AMD 26,670) and the largest aggregate remaining value (AMD 6.32 million). Basic service accounts for 21 of the 25 active subscribers with predicted 12-month churn risk of at least 30%. Across all 726 active subscribers, expected next-year churn is about 71. I propose an initial annual targeted-retention budget of approximately AMD 16,778: the 25 flagged subscribers have a risk-weighted remaining CLV of AMD 167,776; assuming 20% of that proxy is recoverable, I would spend at most half the assumed recovery. This is a planning scenario rather than an empirically estimated return. I would test service improvements, tailored outreach and appropriate offers against a randomized control, measure incremental retained contribution net of costs, and increase the budget only if the pilot supports it. I would also monitor lower-risk but valuable subscribers, update risk estimates as new information arrives and avoid targeting using sensitive demographic variables without appropriate review.

## Supporting results

| Model | Training AIC | Training BIC | Holdout concordance |
|---|---:|---:|---:|
| Exponential | 2375.94 | 2464.94 | 0.725 |
| Weibull | 2365.71 | 2459.40 | 0.728 |
| Log-normal | 2354.89 | 2448.59 | 0.724 |
| Log-logistic | 2358.33 | 2452.02 | 0.726 |
| Generalized gamma | 2356.59 | 2454.97 | 0.724 |

![Survival curves for all five models](img/survival_curves.png)

![CLV distribution](img/clv_distribution.png)

![Remaining CLV by service category](img/clv_by_segment.png)

## Reproduce the results

```bash
python -m pip install -r requirements.txt
python survival_analysis.py
```

The complete code is in [survival_analysis.py](survival_analysis.py). See the [README](README.md) for model parameterization, evaluation caveats and assumptions. Detailed outputs: [model comparison](output/model_comparison.csv), [feature selection](output/feature_selection.csv), [final feature check](output/final_feature_check.csv), [final coefficients](output/final_coefficients.csv), [saved model](output/final_model.json), [customer CLV](output/customer_clv.csv), [segment analysis](output/segment_clv.csv), [retention targets](output/retention_targets.csv), [budget calculation](output/retention_budget.csv).
