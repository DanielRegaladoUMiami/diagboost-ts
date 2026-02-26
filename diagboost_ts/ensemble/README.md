# `ensemble/` — Ensemble Construction

This module decides whether to combine multiple models, how to weight them, and which models belong in the final set.

## Files

### `correlation.py` — Diversity Analysis

Computes pairwise residual correlation between models to assess diversity.

```python
from diagboost_ts.ensemble.correlation import compute_residual_correlation, should_ensemble

corr_dict = compute_residual_correlation(model_residuals)
do_ensemble, reason = should_ensemble(corr_dict, threshold=0.8)
```

**Key insight:** Ensembling only helps when models make different errors. If two models' residuals are highly correlated (ρ > 0.8), their errors are redundant and averaging them provides little benefit. DiagBoostTS only ensembles when residual correlation is low enough to provide genuine diversification.

### `weighting.py` — Model Weighting

Computes ensemble weights based on cross-validation performance.

```python
from diagboost_ts.ensemble.weighting import inverse_rmse_weights, ensemble_predict

weights = inverse_rmse_weights({'sarimax': 14.5, 'prophet': 18.2})
# {'sarimax': 0.556, 'prophet': 0.444}

forecast = ensemble_predict(predictions_dict, weights)
```

**Inverse-RMSE weighting:** `w_i = (1/RMSE_i) / Σ(1/RMSE_j)`. Better-performing models get higher weight, but all contributing models still have non-zero influence.

Also supports `horizon_specific_weights()` for cases where different models perform better at different forecast horizons.

### `mcs.py` — Model Confidence Set

Implements the Model Confidence Set (Hansen, Lunde & Nason, 2011) for statistically rigorous model selection.

```python
from diagboost_ts.ensemble.mcs import ModelConfidenceSet

mcs = ModelConfidenceSet(alpha=0.10)
mcs.fit(loss_dict)
superior_models = mcs.get_mcs()
```

**How it works:**
1. Start with all candidate models
2. Test the null hypothesis: "all remaining models have equal predictive ability"
3. If rejected, remove the worst model
4. Repeat until the null cannot be rejected
5. The surviving set contains the best models with (1-α) confidence

This is more rigorous than simply picking the model with the lowest RMSE, because it accounts for sampling variability in the performance estimates.
