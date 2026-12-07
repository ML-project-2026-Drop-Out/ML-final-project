# Week 4 evidence

Run from the repository root using the application's pinned Python environment:

```bash
python Week4/analysis/generate_evidence.py
```

The script reproduces the four fixed Week 3 models, evaluates component ablations, calculates the proposed 1,000-resample paired bootstrap, and writes `results.json`, held-out predictions and figures. It preserves the original stratified 80/20 split and five stratified training folds with seed 42. It reads the selected parameters and historical search times from the executed Week 3 notebook; it does not rerun the randomized searches. Evaluation times in `results.json` describe this run and are separate from those historical search times.

`Team19_Week4_Evidence.ipynb` displays these results and reconstructs the fitted Pipeline. All 15 code cells are executed. Execution counts 5–9 contain the model comparison, per-class evaluation, tuning evidence, paired bootstrap and ablations. Counts 10–14 contain SHAP and error analysis. `pipeline_output.html` reproduces the Pipeline cell for the presentation evidence appendix.

The exported app's held-out probabilities exactly match the reconstructed XGBoost Pipeline. The deployed configuration remains the model selected in Week 3. The Week 4 ablations are sensitivity analyses: the no-selection variant has higher mean training-CV Dropout AP than the frozen selected Pipeline. No held-out score is used to change the selected configuration. CV scores reuse the folds used for earlier selection and tuning; they are not nested-CV estimates. Bootstrap intervals are conditional on the fitted models and this held-out sample, not estimates of future-cohort performance.
