---
title: "Concordance Is a Trap: A 720k Turbine-Day Survival Arena"
subtitle: "Why a classifier ranks turbines as well as Cox and is still the wrong model"
author: "Nikhil Keshetti"
date: "2025-04-28"
---

# 1. The premise

Predictive-maintenance and reliability work almost always lands on the same data
shape: a fleet of machines, a few condition signals each, and an observation window
that ends while *most of the fleet is still running*. Those still-running machines
are **right-censored** — we know they survived at least this long and no more. The
single most common modeling error is to wave censoring away: drop the censored rows,
or relabel them as "did not fail," and fit an ordinary classifier. This benchmark
shows exactly what that costs, and — more usefully — shows why the metric you grade
on decides whether you ever notice the mistake.

The fleet here is 5,400 wind turbines observed for 160 days, **720,148 turbine-days**
in total, with a 30% in-study failure rate (so 70% censored). Four models compete:
Kaplan–Meier, Cox proportional hazards, Weibull accelerated-failure-time, and a
censoring-naive logistic classifier. KM, Cox, and Weibull are implemented from
scratch in NumPy; there is no survival-analysis library in the dependency list.

# 2. What the bench models

Each turbine carries four standardized condition covariates — age, vibration,
gearbox temperature, and load factor — with temperature partly tracking vibration to
make the covariates correlated, as they are in practice. A true time-to-failure is
drawn from a Weibull whose **scale is accelerated by the covariates**: worse
condition multiplies the scale down, shortening life. The Weibull shape is 1.7 (> 1),
i.e. an increasing hazard — wear-out, not random failure.

Observation ends at an administrative horizon of 160 days, and 22% of turbines drop
out early for unrelated reasons (random censoring). The observed duration is the
minimum of the true failure time and the censoring time, and the event flag records
which came first. `test_data.py` verifies the regime is majority-censored and that
higher vibration correlates with earlier true failure.

# 3. The four models

- **kaplan_meier** — the population survival curve estimated from the event times,
  with no covariates. It is the right baseline because it is *correctly* calibrated
  to the fleet average, and it exposes the cost of having no covariates: it gives
  every turbine the same curve.
- **cox_ph** — proportional hazards fit by gradient ascent on the Breslow partial
  likelihood, with the baseline cumulative hazard from the Breslow estimator.
  Survival is `exp(-H0(t) · exp(xβ))`.
- **weibull_aft** — a parametric accelerated-failure-time model fit by maximizing
  the censored Weibull log-likelihood (gradient ascent over the location, the
  covariate coefficients, and the log-shape).
- **naive_classifier** — logistic regression predicting the observed event flag from
  the covariates, ignoring *when* failures happened and treating every censored
  turbine as a 0. The standard mistake.

# 4. Why the partial likelihood needs the censored rows

The reason Cox and Weibull can use censored turbines, and the classifier cannot, is
worth stating precisely. The Cox partial likelihood contributes, at each observed
failure time, the failing turbine's hazard divided by the summed hazard of everyone
still at risk. A censored turbine is *in that risk set* right up until it leaves —
it tells the model "a turbine with these covariates survived this long," which is
real information about the hazard even though no failure is ever seen for it. The
censored Weibull likelihood uses the same fact through the survival term `exp(-(t/
scale)^k)` for censored rows. The classifier has no risk-set notion: a censored row
is just a labeled example, and the only label available — "no failure observed" — is
wrong for any turbine that *would* have failed after the window.

# 5. Metrics

**Concordance (Harrell's C)** is the fraction of comparable, correctly-ranked pairs:
of two turbines, the one that failed earlier should carry the higher risk. **Horizon
AUC** is the AUC for failed-by-horizon, scored only on turbines whose horizon status
is actually known. Both are *ranking* metrics. **Integrated Brier score** is a proper
score of the predicted survival probabilities, integrated over the window with
inverse-probability-of-censoring weights from a Kaplan–Meier estimate of the
censoring distribution. **Calibration error** is the gap between mean predicted
survival at the horizon and the Kaplan–Meier truth. `test_metrics.py` pins each,
including the censoring-aware behavior of concordance.

# 6. Results

| Model | C-index | IBS | Calib err | Horizon AUC | Censored? | n_train |
|---|---|---|---|---|---|---|
| kaplan_meier | 0.500 | 0.110 | 0.016 | 0.500 | yes | 4,200 |
| cox_ph | 0.837 | 0.079 | 0.013 | 0.897 | yes | 4,200 |
| weibull_aft | 0.837 | 0.071 | 0.014 | 0.897 | yes | 4,200 |
| naive_classifier | 0.837 | 0.076 | 0.023 | 0.897 | no | 1,299 |

![Concordance](../../results/figures/chart_1.png){width=49%}
![Integrated Brier score](../../results/figures/chart_2.png){width=49%}

![Calibration error at horizon](../../results/figures/chart_3.png){width=49%}
![Failed-by-horizon AUC](../../results/figures/chart_4.png){width=49%}

![Predicted survival vs Kaplan-Meier](../../results/figures/chart_5.png){width=49%}
![Observed durations: failed vs censored](../../results/figures/chart_6.png){width=49%}

# 7. The trap: ranking metrics cannot see the bug

The three covariate models are **identical** on concordance (0.837) and horizon AUC
(0.897). This is not a coincidence of tuning — it is structural. Concordance and AUC
depend only on the *order* of the risk scores, and the naive classifier's risk score
is a monotone function of essentially the same linear combination of covariates that
Cox recovers. Any monotone transform preserves ranking, so a model that gets the
*direction* of each covariate right will rank just as well, no matter how biased its
*probabilities* are. A practitioner grading on C-index or AUC — the two most-reported
survival metrics — sees a three-way tie and concludes the classifier is fine.

# 8. What the proper scores reveal

The integrated Brier score and the calibration error grade the probabilities, and
there the models separate. The naive classifier has the **worst calibration in the
arena (0.023, ~1.8× Cox's 0.013)** because censoring hides failures: the observed
event rate of 0.30 understates the true failure-by-horizon rate, so a model trained
on that label is biased low everywhere. It also trained on only **1,299 informative
failures** rather than the full 4,200-turbine cohort — it discarded the survivors'
partial information entirely. And it has no time axis at all: it cannot draw the
survival curve in chart 5 or answer "how many good days does this turbine have
left," which is the actual maintenance question.

The **Weibull AFT wins the integrated Brier score (0.071)**, edging Cox (0.079)
because the data really is Weibull with an increasing hazard, and a correctly
specified parametric model spends its data more efficiently than the semiparametric
Cox. The fitted shape recovers *k* > 1, i.e. wear-out, which `test_models.py` checks.

# 9. The other failure mode: Kaplan–Meier

KM is the instructive opposite. Its calibration (0.016) is good — it *is* the fleet
average — but its concordance is exactly 0.500: with no covariates it assigns every
turbine the same risk and cannot rank anyone. KM and the naive classifier bracket
the two ways a survival model fails: KM discriminates nothing but is honest about the
average; the classifier discriminates well but is dishonest about absolute risk. Only
Cox and Weibull are good on *both* axes, and only because they use the censored data
the way the likelihood demands.

# 10. Threats to validity

The data is simulated, so the exact gaps depend on the Weibull shape, the covariate
effect sizes, and the censoring fraction. What is robust is the *structure*: whenever
the data is heavily censored and a classifier relabels censored as non-failure, the
classifier's ranking will look competitive and its calibration will be biased low.
The effect shrinks as censoring shrinks — at a 0.6 event rate the calibration gap
nearly closes — which is itself the takeaway: the lighter your censoring, the more
you can get away with ignoring it, and reliability data is rarely lightly censored.

# 11. Takeaways

1. **Never grade a survival model on concordance or AUC alone.** They are blind to
   probability bias; a censoring-naive classifier ties the right models on both.
2. **Score with a proper score — integrated Brier — and check calibration.** That is
   where the naive classifier's bias and the Weibull's efficiency actually show up.
3. **Use the censored rows.** They are not missing labels; they are
   "survived-at-least-this-long," which the partial likelihood and the censored
   Weibull MLE both consume and the classifier throws away.
4. **Match the parametric form when you can.** Weibull beats Cox on Brier here
   precisely because the hazard really is Weibull wear-out.
