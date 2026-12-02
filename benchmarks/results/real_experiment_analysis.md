# Graphical Analysis: Adult Census DP-CLARA Run

![DP-CLARA Adult Census result chart](./real_experiment_analysis.png)

Source metrics: [`real_experiment.json`](./real_experiment.json)

## Experiment setup

This run used 32,561 UCI Adult rows and all five features configured in
DP-CLARA (`age`, `education_num`, `hours_per_week`, `sex`, `workclass`).
The DP release used `k=8`, `r=3`, `t=5`, and `q=0.1`; its reported composed
epsilon is **1.4757**, and the database fit took **6.85 seconds**.

## Clustering utility

Mean nearest-center Gower distance, averaged over numeric and categorical
features, was:

- **DP-CLARA:** 0.09851
- **No-noise CLARA:** 0.07611
- **Random rows:** 0.08292

The no-noise CLARA and random-row backgrounds are non-private host-side
baselines. DP-CLARA has the largest Gower distortion in this one run.

The existing numeric-only KMeans comparison is supplementary: mean nearest
center squared distance was **191.76** for DP-CLARA and **60.73** for KMeans.
It uses original numeric scales and excludes categorical features.

## KernelSHAP fidelity

A logistic-regression model predicts whether Adult income is above $50K. It
was trained on an 80% training split using the five configured features.
KernelSHAP attributions for 16 held-out instances were compared with a
uniform 512-row reference background drawn from the training split. All five
feature attributions were scored:

| Background | Attribution RMSE | Attribution MAE | Attribution R² |
|---|---:|---:|---:|
| Random rows | 0.03513 | 0.02631 | 0.8353 |
| No-noise CLARA | 0.00846 | 0.00701 | 0.9905 |
| DP-CLARA | 0.02841 | 0.01867 | 0.8923 |

These are agreement scores with the selected finite reference background;
they are not global model accuracy or an intrinsic explanation guarantee.
DP-CLARA uses its released center weights in the KernelSHAP background.

## Interpretation limits

This is one randomized DP run, not an epsilon sweep, confidence interval, or
formal privacy certification. Single runs vary widely: two earlier runs of
this same configuration gave DP-CLARA attribution RMSEs of 0.0138 and 0.0127,
against 0.0284 here. Use the multi-seed sweep for Gower distortion; KernelSHAP
fidelity has not yet been repeated across seeds. Baselines, model training, and utility/fidelity
evaluation are computed from the host-side Adult copy and are not protected
by the database release's epsilon. The composed mechanism and OpenDP
dependency configuration still need independent review.

## Recreate the chart

```powershell
python benchmarks/plot_real_result.py
```
