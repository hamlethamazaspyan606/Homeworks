# Homework 3 — Survival Analysis

DS 223 Marketing Analytics | Karen Hovhannisyan

This project uses the supplied `telco.csv` dataset to model subscriber churn, compare parametric accelerated failure time (AFT) models, estimate customer lifetime value (CLV), and propose a retention budget. The dataset contains 1,000 subscribers, of whom 274 churned and 726 were right-censored. Tenure is treated as months and `churn = Yes` is the observed event. Subscriber ID is used for identification, not prediction.

## Run the analysis

From the `HW3` folder, using Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python survival_analysis.py
```

On Windows, `py` can replace `python` if necessary. The script generates the CSV outputs and figures. The included report describes the default run. To change the financial assumptions, for example:

```bash
python survival_analysis.py --margin 1300 --discount 0.10 --horizon 24 --risk-threshold 0.30 --save-rate 0.20 --budget-share 0.50
```

## Files

- `survival_analysis.py`: complete data preparation, model fitting, comparison, feature selection, plotting, CLV, and budget calculations.
- `data/telco.csv`: original course dataset.
- `report.md`: findings and interpretation; includes links to the figures and model results.
- `requirements.txt`: Python packages.
- `img/`: all-model survival plot, CLV distribution, and segment chart.
- `output/`: model comparison, feature selection, final model and coefficients, customer-level CLV, segment summaries, retention targets, and budget.

## Method

Five distributions are compared using right-censored maximum likelihood: exponential, Weibull, log-normal, log-logistic, and generalized gamma. The exponential is a restricted Weibull model. The generalized gamma has a common scale and shape so it is an AFT model. SciPy is used to implement these likelihoods rather than relying on lifelines. The three named AFT regression fitters and generalized gamma regression are described in the [lifelines fitter documentation](https://lifelines.readthedocs.io/en/latest/lifelines.fitters.html).

A fixed, stratified 80/20 split is used to compare AIC/BIC on the training sample and Harrell-style concordance on comparable pairs in the holdout sample (tied observed times are omitted). Model choice favors parsimony when training AIC is within two points of the best model. Backward likelihood-ratio tests at 5% select entire predictor groups, including categorical predictors. The selected family is then refitted on all available observations and retained features are checked again. The reported holdout discrimination is for the training-selected fit, not independent validation of the final full-data refit. Coefficient p-values after selection are exploratory. Customer attributes are treated as fixed, and the data lack timestamps for changes in attributes, so a prospective validation with point-in-time features is necessary before deployment. Extrapolation beyond observed tenure should be treated cautiously.

## CLV and retention budget assumptions

Following the course survival-analysis slides (slides 151–156), assume a monthly contribution margin of AMD 1,300, a 10% nominal annual discount rate (monthly rate 0.10/12), and a 24-month horizon. For all subscribers, inception CLV uses survival probabilities for months 1–24. For active subscribers, remaining CLV uses conditional survival S(t+h)/S(t), where t is their observed current tenure. Churned subscribers have zero remaining CLV. The next-year churn probability is 1 − S(t+12)/S(t).

The budget is a planning scenario, not a proven optimum: flag active subscribers whose next-year churn probability is at least 30%, sum risk-weighted remaining CLV for that group, assume a campaign recovers 20% of this proxy and budget 50% of that potential recovery. These last three assumptions are illustrative and configurable, since the dataset includes no retention experiment or actual customer-level monthly margins. A randomized retention pilot should estimate true incremental value before expanding spending. Only use customer-level records in a repository if authorized; a private course repository is preferable where possible.
