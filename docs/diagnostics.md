# DiagBoostTS Diagnostics Documentation

## Overview

The diagnostic battery is the brain of DiagBoostTS. After each model prediction, 7 statistical tests run on the residuals to identify specific pathologies. Each failure maps to a targeted correction.

DiagBoostTS recognizes a fundamental truth: **a good forecast isn't just about accuracy—it's about understanding what your model is missing**. Rather than blindly applying a single forecasting algorithm, the diagnostic approach treats residuals as diagnostic signals. When a test fails, it tells you exactly what went wrong and what to do about it.

The 7-test battery forms a complete diagnostic suite:
- **Tests 1-2** detect temporal dependence (autocorrelation)
- **Test 3** checks structural stationarity
- **Tests 4-5** examine variance behavior
- **Test 6** identifies information in exogenous variables
- **Test 7** evaluates distributional assumptions

This sequential testing approach is far more efficient than grid-searching over dozens of model configurations. Each correction is surgical: targeted to the specific pathology detected.

---

## The 7 Tests

### 1. Ljung-Box Test

**What it detects:**
Autocorrelation in residuals across multiple lags simultaneously. If residuals are significantly autocorrelated, the model has failed to capture temporal patterns in the data.

**How it works intuitively:**
Imagine your residuals as a time series themselves. The Ljung-Box test asks: "Are these residuals behaving like random noise, or do they still contain predictable patterns?" It measures whether the residuals at time *t* are related to residuals at times *t-1*, *t-2*, ..., *t-h*. If the answer is yes, the model is incomplete.

**Null hypothesis:**
H₀: The residuals are independently distributed (i.e., they exhibit no autocorrelation up to lag *h*).

**Test statistic:**
```
Q = n(n+2) * Σ[k=1 to h] (ρ̂²ₖ)/(n-k)
```

Where:
- *n* is the sample size
- *ρ̂ₖ* is the sample autocorrelation at lag *k*
- *h* is the number of lags tested

The Q statistic approximately follows a chi-squared distribution with *h* degrees of freedom under H₀.

**Parameters (DiagBoostTS defaults):**
- α = 0.05 (significance level)
- h = min(10, n//5) (number of lags, adaptive to sample size)

**Intuition behind the statistic:**
The test sums squared autocorrelations weighted by a factor that accounts for decreasing reliability at larger lags. Large Q values indicate strong, systematic autocorrelation.

**What a failure means:**
If p-value < α, reject H₀. **Your residuals contain autocorrelation.** The model has left predictable temporal structure on the table. Common causes:
- Missing AR (autoregressive) component
- Insufficient lag terms in the original model
- Missing exogenous variables that drive temporal clustering
- Incorrect differencing order

**Correction triggered:**
→ **AR Correction** (fitting an AR model to residuals to recover missed temporal structure)

**When this test matters most:**
For any time series with temporal continuity (stock prices, demand forecasts, temperature). Less critical for purely random data.

---

### 2. ACF Lag-1 Test

**What it detects:**
Immediate serial dependence. Specifically, whether the first-order autocorrelation coefficient |ρ₁| exceeds a threshold, indicating that residuals at time *t* are directly correlated with residuals at time *t-1*.

**How it works intuitively:**
This is a simplified, ultra-fast version of the Ljung-Box test. Instead of looking at all lags simultaneously, it asks a single question: **"Is my most recent residual a good predictor of my next residual?"** If yes, you're missing a first-order dependency structure.

**Null hypothesis:**
H₀: ρ₁ = 0 (no correlation between residuals at lag 1)

**Test statistic:**
```
ρ̂₁ = Σ[(eₜ - ē)(eₜ₋₁ - ē)] / Σ[(eₜ - ē)²]
```

Where:
- *eₜ* is the residual at time *t*
- *ē* is the mean of residuals
- We reject H₀ if |ρ̂₁| > threshold

**Parameters (DiagBoostTS defaults):**
- threshold = 0.3 (typical for identifying "meaningful" first-order correlation)

**Intuition:**
A correlation of 0.3 means ~9% of the variance in the next residual is explained by the current residual. Historically, 0.3 is considered the boundary between "noise" and "signal."

**What a failure means:**
If |ρ̂₁| > 0.3, **there is a first-order dependence.** This is the most common pathology in time series forecasting. Your model is missing an AR(1) component or equivalent. Examples:
- ARIMA(0,0,0) applied to data that needs ARIMA(1,0,0)
- Linear regression on serially dependent data
- Insufficient lag structure in a custom model

**Correction triggered:**
→ **AR Correction** (fitting AR(p) to residuals, where p is determined by PACF)

**When this test matters most:**
Extremely common and important. This test catches the single most frequent forecasting mistake: ignoring that yesterday's error often predicts today's.

---

### 3. Augmented Dickey-Fuller (ADF) Test

**What it detects:**
Non-stationarity in the residuals. If residuals are non-stationary (e.g., they have a trending mean or changing variance), the modeling assumptions have been violated.

**How it works intuitively:**
Think of stationarity as the statistical "balance point" of a time series. A stationary series oscillates around a fixed mean. Non-stationary series drift or trend. The ADF test checks whether residuals are drifting, which would indicate your model didn't adequately remove the deterministic trend or random walk component from the original data.

**Null hypothesis:**
H₀: The residuals follow a unit root process (non-stationary).
H₁: The residuals are stationary.

**Test statistic:**
The ADF test runs an augmented regression:
```
Δeₜ = α + βeₜ₋₁ + Σ[j=1 to p] γⱼΔeₜ₋ⱼ + εₜ
```

The test statistic is the t-ratio for β. It follows the Dickey-Fuller distribution (not standard normal).

**Parameters (DiagBoostTS defaults):**
- p = number of lags (selected to remove autocorrelation in Δeₜ)
- α = 0.05

**Intuition:**
If the residuals are truly white noise, β should be 0 (no mean-reverting tendency). If β is significantly negative, the series mean-reverts, suggesting stationarity.

**What a failure means:**
If p-value > α, fail to reject H₀. **Your residuals are non-stationary.** This is a serious structural problem:
- The original time series may have had a unit root that wasn't properly differenced away
- The differencing order `d` in ARIMA(p,d,q) was insufficient
- The trend wasn't fully captured

**Correction triggered:**
→ **Differencing Adjustment** (increase the differencing order or fractional differencing parameter)

**When this test matters most:**
Critical for data with trends (GDP, stock prices, cumulative measures). Less relevant for mean-reverting data (volatility, interest rate spreads).

---

### 4. Breusch-Pagan Test

**What it detects:**
Heteroscedasticity: non-constant variance in residuals. If |eₜ| grows over time (or shrinks), the variance structure is time-dependent, and uncertainty quantification becomes biased.

**How it works intuitively:**
Imagine plotting residuals over time. In a well-specified model, they should scatter randomly around zero with roughly the same width throughout. Heteroscedasticity appears as a "funnel" shape: residuals are small early in the series and large later (or vice versa). This is common in financial data, where volatility clusters.

**Null hypothesis:**
H₀: Var(eₜ) = σ² (constant variance, homoscedasticity)

**Test statistic:**
```
BP = (S₀ - S₁)²/(2S₁²)  [simplified form]
```

Or more formally, regress e²ₜ on a set of predictors (often lagged absolute residuals):
```
e²ₜ = α + Σ[j=1 to p] βⱼ|eₜ₋ⱼ| + εₜ
```

The test statistic is n × R² of this auxiliary regression, following a χ² distribution.

**Parameters (DiagBoostTS defaults):**
- p = 1 or 2 (number of lagged terms)
- α = 0.05

**Intuition:**
The auxiliary regression captures how past residual magnitudes predict current ones. High explanatory power suggests variance is not constant.

**What a failure means:**
If p-value < α, reject H₀. **Your residuals exhibit heteroscedasticity.** The model's variance changes over time. Consequences:
- Prediction intervals are too wide in some periods, too narrow in others
- OLS/standard regression estimates are unbiased but inefficient
- Confidence intervals and hypothesis tests are unreliable

Common in:
- Financial returns (volatility clustering)
- Demand forecasts (large events cause larger swings)
- Temperature (seasonal variance differences)

**Correction triggered:**
→ **Transform Correction** (apply variance-stabilizing transformation like Box-Cox, square root, or log)

**When this test matters most:**
Essential for financial and high-volatility forecasts. Important whenever you need reliable uncertainty quantification (prediction intervals, confidence bounds).

---

### 5. ARCH Test (Autoregressive Conditional Heteroscedasticity)

**What it detects:**
Volatility clustering specifically: the tendency of large residuals (in absolute value) to be followed by large residuals. This is distinct from simple heteroscedasticity and indicates that conditional variance follows its own time series structure.

**How it works intuitively:**
ARCH detects a specific type of heteroscedasticity: shocks to volatility persist. In financial markets, a large market move (high |return|) is often followed by more large moves, then a return to calm. This is volatility clustering. The ARCH test asks: "Does the variance of my residuals depend on past squared residuals?"

**Null hypothesis:**
H₀: No ARCH effects (variance is homoscedastic or depends only on exogenous factors)

**Test statistic:**
Regress e²ₜ on lagged squared residuals:
```
e²ₜ = α + Σ[j=1 to q] βⱼe²ₜ₋ⱼ + εₜ
```

The test statistic is n × R² of this regression, following χ²(q).

Intuitively: If βⱼ > 0 (statistically significant), past squared residuals predict current variance.

**Parameters (DiagBoostTS defaults):**
- q = 1 (test for ARCH(1) effects)
- α = 0.05

**What a failure means:**
If p-value < α, reject H₀. **Your residuals exhibit ARCH effects—volatility clustering.** The variance at time *t* depends on the squared residual at time *t-1*:

```
Var(eₜ | eₜ₋₁) ∝ e²ₜ₋₁
```

This is especially common in:
- Financial returns (stock prices, forex, crypto)
- Options pricing residuals
- Credit spreads
- Any high-frequency financial data

**Correction triggered:**
→ **GARCH Correction** (fit GARCH(1,1) model to volatility and adjust residuals)

**When this test matters most:**
Critical for financial forecasting. Less important for weather, demand, or macro forecasts unless they contain extreme events.

**Relationship to Breusch-Pagan:**
Breusch-Pagan detects general heteroscedasticity (variance changes). ARCH specifically detects *conditional* heteroscedasticity (variance depends on recent shocks). Both can fail simultaneously, but ARCH identifies the dynamic structure that makes GARCH the natural correction.

---

### 6. Exogenous Correlation Test

**What it detects:**
Correlation between residuals and any available exogenous variables. If residuals correlate with exogenous variables, those variables carry predictive information that the model isn't using.

**How it works intuitively:**
Imagine you're forecasting sales. You fit a model based only on past sales. But you have data on advertising spend, holidays, competitor actions, etc. The Exogenous Correlation test asks: "Are my residuals related to these external factors?" If yes, you're leaving information on the table.

**Null hypothesis:**
H₀: Corr(eₜ, xⱼ,ₜ) = 0 for all exogenous variables xⱼ

**Test statistic:**
For each exogenous variable xⱼ, compute:
```
rⱼ = Σ[(eₜ - ē)(xⱼ,ₜ - x̄ⱼ)] / √[Σ(eₜ - ē)² × Σ(xⱼ,ₜ - x̄ⱼ)²]
```

Test if |rⱼ| > critical value (typically √(z²₀.₉₇₅/n) ≈ 1.96/√n).

**Parameters (DiagBoostTS defaults):**
- α = 0.05 (correlation significance threshold)
- Only variables with |rⱼ| > threshold trigger the correction

**Intuition:**
A correlation of 0.15-0.25 might seem small but is actually quite meaningful for forecasting. Even weak exogenous correlations, when persistent, compound into substantial predictive power.

**What a failure means:**
If significant correlations exist between residuals and exogenous variables, **your model is incomplete.** The model hasn't incorporated available information. This is especially problematic because:
- Unlike autocorrelation (an internal data structure), exogenous information is *external choice*
- Ignoring exogenous variables leaves "free" performance on the table
- This is often a sign of poor feature engineering

**Correction triggered:**
→ **Feature Addition** (identify top-k exogenous variables most correlated with residuals and add to model)

**When this test matters most:**
Very important for real-world forecasting where multiple data streams are available (retail, energy, logistics, weather-dependent forecasts). Less relevant for pure time series with no external information.

**Practical importance:**
This test often reveals low-hanging fruit: quick wins by including obvious external factors the modeler overlooked.

---

### 7. Shapiro-Wilk Test

**What it detects:**
Non-normality in residuals. If residuals depart significantly from a normal distribution, the parametric uncertainty quantification (prediction intervals from Gaussian assumptions) becomes unreliable.

**How it works intuitively:**
Most forecasting uncertainty quantification assumes residuals are normally distributed (bell curve). The Shapiro-Wilk test checks this assumption. Non-normal residuals might have heavy tails (extreme events more common than expected), skewness, or multimodality. Heavy-tailed residuals mean your prediction intervals are too narrow, leaving you vulnerable to surprises.

**Null hypothesis:**
H₀: The residuals follow a normal distribution

**Test statistic:**
```
W = (Σᵢ aᵢe₍ᵢ₎)² / Σᵢ(eᵢ - ē)²
```

Where:
- e₍ᵢ₎ are the order statistics (sorted residuals)
- aᵢ are coefficients based on the normal distribution

W ranges from 0 to 1. Small W indicates departure from normality.

**Parameters (DiagBoostTS defaults):**
- α = 0.05
- Works best for sample sizes < 5000

**Intuition:**
The Shapiro-Wilk test compares the variance of linearly weighted order statistics to the sample variance. Normal data have a specific "shape" when ordered; deviations from this shape suggest non-normality.

**What a failure means:**
If p-value < α, reject H₀. **Your residuals are non-normal.** Common patterns:
- **Heavy tails:** Extreme values more frequent than normal distribution predicts. Example: financial returns have more crashes and rallies than a normal model expects.
- **Skewness:** Asymmetric distribution. Example: forecast errors tend to be biased in one direction.
- **Multimodality:** Multiple peaks in the distribution. Example: residuals cluster at different levels.

Consequences:
- Prediction intervals are unreliable
- 95% prediction intervals might actually contain 91% or 97% of future observations
- Extreme events are systematically under/over-estimated

**Correction triggered:**
→ **Uncertainty Switch** (replace parametric prediction intervals with distribution-free conformal prediction intervals)

**When this test matters most:**
Critical if you need reliable uncertainty quantification (any decision-critical forecast). Less critical if you only care about point forecasts.

**Why conformal prediction?**
Distribution-free methods don't assume normality and provide valid coverage even for non-normal data. They're more robust but slightly less efficient (wider intervals) than optimal parametric intervals.

---

## Priority Ordering

The 7 tests are evaluated in a strict priority order. This matters for several reasons:

### The Priority Order
1. **Ljung-Box** → AR correction
2. **ACF Lag-1** → AR correction
3. **ADF** → Differencing adjustment
4. **Breusch-Pagan** → Transform correction
5. **ARCH** → GARCH correction
6. **Exogenous Correlation** → Feature addition
7. **Shapiro-Wilk** → Uncertainty switch

### Why This Order?

**Tests 1-2 (Autocorrelation) — Highest Priority**
Autocorrelation is the most common pathology in time series. Failing to correct it contaminates all subsequent analysis:
- Ignoring autocorrelation inflates R² and makes false tests reject too often
- Autocorrelated residuals bias all other diagnostics
- AR correction is the most impactful adjustment
- Correcting AR structure first ensures later tests are valid

*Order detail:* Ljung-Box before ACF because Ljung-Box tests the full correlation structure across multiple lags, catching patterns that ACF lag-1 might miss.

**Test 3 (Stationarity) — High Priority**
Non-stationary residuals violate the fundamental assumptions of forecasting:
- A drifting residual series suggests the model output isn't properly detrended
- Fixing non-stationarity via differencing is a structural correction that affects all downstream analyses
- Must come after autocorrelation because autocorrelated non-stationary residuals need different treatment than stationary autocorrelated ones

**Tests 4-5 (Variance Structure) — Medium Priority**
Heteroscedasticity affects the efficiency of estimates and reliability of prediction intervals, but doesn't bias point forecasts:
- Breusch-Pagan (general heteroscedasticity) before ARCH because it's a broader test; ARCH is a specific type
- Correcting general heteroscedasticity via transformation often resolves ARCH effects automatically
- These tests assume residuals are already roughly centered (hence come after autocorrelation/differencing fixes)

**Test 6 (Feature Correlation) — Medium-Low Priority**
Feature addition is a modeling choice:
- Comes later because exogenous correlations are orthogonal to the autocorrelation/stationarity issues
- Meaningful only if the fundamental residual pathologies are corrected first
- Adding features to autocorrelated residuals is less effective than first correcting the autocorrelation

**Test 7 (Normality) — Lowest Priority**
Non-normality primarily affects uncertainty quantification, not point forecast accuracy:
- Point forecasts (the main output) are unbiased even with non-normal residuals
- Uncertainty intervals are affected, but this is secondary to forecast accuracy
- Comes last because it doesn't require correcting the model itself—only the inference method

### In Practice

This priority ordering creates a natural hierarchy:
```
Step 1-2:  Fix temporal structure        (AR correction)
Step 3:    Fix stationarity              (Differencing)
Step 4-5:  Fix variance behavior         (Transform or GARCH)
Step 6:    Incorporate external info     (Feature addition)
Step 7:    Adjust uncertainty method     (Switch to conformal)
```

Each step assumes earlier steps are complete. For example, when adding features (step 6), the model has already addressed autocorrelation, non-stationarity, and heteroscedasticity, making the exogenous variable effects easier to identify.

---

## Corrections

When a diagnostic test fails, a specific correction is applied. This section details each correction mechanism.

### AR Correction

**Triggered by:** Ljung-Box test failure OR ACF lag-1 failure

**Purpose:** Recover temporal structure that the original model missed.

**How it works:**

1. **Fit ARIMA(p,0,0) to residuals**
   - Use PACF (Partial Autocorrelation Function) to select the AR order p
   - PACF identifies the minimal autoregressive structure needed
   - Typical values: p ∈ {1, 2, 3}

2. **Generate AR prediction correction**
   - Fit the AR(p) model: eₜ = φ₁eₜ₋₁ + φ₂eₜ₋₂ + ... + φₚeₜ₋ₚ + νₜ
   - Predict next residual(s): ê_{T+h} = φ₁e_T + φ₂e_{T-1} + ... + φₚe_{T-p+1}
   - This ê_{T+h} becomes the "correction" to add to the original forecast

3. **Update forecast**
   - ŷ_{T+h} (corrected) = ŷ_{T+h} (original) + ê_{T+h}

**Intuition:**
If residuals follow an AR pattern, we can predict future residuals. By predicting and correcting for them, we improve the original forecast.

**Example:**
```
Original model:  ARIMA(1,0,0) forecast for tomorrow = 100
Residuals show:  AR(1) with φ₁ = 0.4, today's residual = 5
AR correction:   ê_{T+1} = 0.4 × 5 = 2
Corrected forecast: 100 + 2 = 102
```

**When it's effective:**
Almost always improves forecasts for the next 1-2 steps. Becomes less reliable further into the future as the AR correction decays.

**Convergence:**
If AR correction repeatedly fits the same AR(p), but RMSE doesn't improve, the algorithm stops to avoid overfitting.

---

### GARCH Correction

**Triggered by:** ARCH test failure

**Purpose:** Model volatility clustering to improve uncertainty quantification and variance-adjusted forecasts.

**How it works:**

1. **Fit GARCH(1,1) to squared residuals**
   ```
   σ²ₜ = ω + αe²ₜ₋₁ + βσ²ₜ₋₁
   ```
   - ω: constant term (baseline volatility)
   - α: ARCH effect (response to recent shocks)
   - β: GARCH effect (persistence of volatility)
   - Typical values: α ∈ [0.05, 0.2], β ∈ [0.7, 0.95]

2. **Extract standardized residuals**
   ```
   ζₜ = eₜ / σₜ
   ```
   - These should now be closer to i.i.d. (independent, identically distributed)

3. **Forecast conditional variance**
   ```
   σ²_{T+1|T} = ω + αe²_T + βσ²_T
   ```
   - Prediction intervals are widened in high-volatility periods, narrowed in calm periods

**Parameters:**
- GARCH(1,1) is standard; higher orders rarely needed
- Usually estimated via Maximum Likelihood Estimation (MLE)

**When it's effective:**
Critical for financial forecasting. Dramatically improves the reliability of prediction intervals in volatile periods.

**Example:**
```
During market calm:
  σ²_T = 0.001  →  95% PI: [98, 102]

During market stress:
  σ²_T = 0.004  →  95% PI: [96, 104]  (wider)
```

---

### Feature Addition

**Triggered by:** Exogenous Correlation test failure

**Purpose:** Incorporate external information the model missed.

**How it works:**

1. **Identify top-k exogenous variables**
   - Rank all available exogenous variables by |correlation with residuals|
   - Select top-k (default k=2-3) to avoid over-fitting

2. **Re-fit model with new features**
   - If original model was ARIMA, could switch to ARIMAX (with exogenous variables)
   - If original was ML-based, add features to the feature set
   - Re-estimate all parameters

3. **Check improvement**
   - Compare RMSE before/after
   - If improvement < threshold, keep only very important features
   - Stops if the same features are added repeatedly with no benefit

**Example:**
```
Sales forecasting, residuals correlate with:
  - Advertising spend (r = 0.35)
  - Competitor price (r = -0.28)
  - Holiday indicator (r = 0.42)

Add holiday indicator first (strongest), re-fit model.
Re-check residuals for remaining exogenous correlations.
```

**Practical note:**
This correction often yields the largest accuracy gains because it recovers "free" information.

---

### Fourier Correction

**Triggered by:** Residuals exhibit seasonality patterns (detected via spectral analysis or seasonal ACF)

**Purpose:** Capture seasonal patterns missed by the base model.

**How it works:**

1. **Detect seasonal period** (via FFT or ACF at seasonal lags)
   - Common periods: 12 (monthly), 7 (weekly), 365.25 (daily)

2. **Add Fourier terms**
   ```
   sin(2πt × k / season_period)
   cos(2πt × k / season_period)
   ```
   - k = 1, 2, ... K (typically K = 2-3)
   - Flexible, non-parametric way to capture seasonality

3. **Re-fit model with Fourier regressors**
   - Updates prediction formula to include seasonal components

**When used:**
Less common than other corrections because many models (ARIMA with seasonal differencing, Prophet, etc.) already handle seasonality. Useful if base model is inadequate.

---

### Transform Correction

**Triggered by:** Breusch-Pagan test failure

**Purpose:** Stabilize variance to achieve homoscedasticity.

**How it works:**

1. **Detect heteroscedasticity pattern**
   - Variance increasing over time? → Square root or log transformation
   - Variance related to level? → Box-Cox transformation

2. **Apply variance-stabilizing transformation**
   ```
   Box-Cox: y(λ) = (y^λ - 1) / λ,  λ ≈ 0-0.5
   Log:     y_transformed = log(y + c)
   Sqrt:    y_transformed = sqrt(y)
   ```

3. **Refit model on transformed data**
   - Model now works with stabilized variance
   - Predictions transformed back to original scale

4. **Verify Breusch-Pagan passes**
   - Check residuals of transformed model
   - Should now have constant variance

**Example:**
```
Original residuals: variance(e_t | t ∈ [1,100]) = 0.01
                   variance(e_t | t ∈ [900,1000]) = 0.25

After sqrt transform:
                   variance(e_t | t ∈ [1,100]) = 0.001
                   variance(e_t | t ∈ [900,1000]) = 0.003
```

---

### Differencing Adjustment

**Triggered by:** Augmented Dickey-Fuller test failure

**Purpose:** Achieve stationarity by removing trends or unit roots.

**How it works:**

1. **Assess current differencing order**
   - If original model is ARIMA(p, d, q), current d is known
   - If d=0 and ADF fails, try d=1
   - If d=1 and ADF fails, try d=1.5 (fractional differencing)
   - If d=1.5 and ADF fails, try d=2 (rare)

2. **Apply differencing**
   - First differencing: Δyₜ = yₜ - yₜ₋₁
   - Fractional differencing: weights = (1-L)^λ where λ ∈ (0,1)
   - Second differencing: Δ²yₜ = Δyₜ - Δyₜ₋₁

3. **Refit model on differenced data**
   - Updated model captures the new data structure

4. **Verify ADF passes on residuals**

**Caution:**
Over-differencing (d too large) introduces artificial correlation. The algorithm stops if ADF keeps failing after d=2.

---

### Uncertainty Switch

**Triggered by:** Shapiro-Wilk test failure

**Purpose:** Use distribution-free uncertainty quantification instead of parametric.

**How it works:**

1. **From:** Parametric prediction intervals
   - Assume residuals ~ N(0, σ²)
   - 95% PI: ŷ ± 1.96σ

2. **To:** Conformal prediction intervals
   - Distribution-free approach: builds intervals from empirical quantiles of residuals
   - 95% PI: [ŷ + quantile(e, 0.025), ŷ + quantile(e, 0.975)]

3. **Advantages:**
   - Valid under ANY residual distribution, not just normal
   - More robust to heavy tails
   - Guaranteed empirical coverage (if enough historical residuals)

4. **Trade-off:**
   - Intervals may be slightly wider than optimal parametric intervals
   - More data needed to reliably estimate quantiles

**Example:**
```
Parametric (assumes normality):
  95% PI = [98.5, 101.5]  (width: 3)

Conformal (empirical):
  95% PI = [97.8, 102.1]  (width: 4.3)

If true distribution has heavy tails, conformal has better coverage.
```

---

## The Iteration Loop

DiagBoostTS runs diagnostics iteratively. Here's the full loop with a concrete example.

### Algorithm Outline

```
FOR iteration = 1 to max_iterations:
  1. Fit base model
  2. Generate residuals
  3. Run 7 diagnostic tests (in priority order)
  4. Identify first failed test
  5. IF no tests fail → STOP (all pass, we're done)
  6. ELSE apply the corresponding correction
  7. Track RMSE improvement
  8. IF no improvement > threshold → STOP (no progress)
  9. IF same correction applied twice with no benefit → STOP
  10. INCREMENT iteration counter
```

### Concrete Example: Demand Forecasting

**Context:**
Sales demand for a retail chain, monthly data from 2015-2023 (108 observations).

**Iteration 0 (Baseline)**

1. Fit ARIMA(1,0,0) (a simple AR model)
2. Generate residuals
3. Run tests:
   - Ljung-Box: **p = 0.008** ❌ FAIL (autocorrelation present)
   - (other tests deferred, Ljung-Box has highest priority)
4. **Action:** Apply AR Correction
5. RMSE improves from 8.5 to 7.2 (+15%)

**Iteration 1**

1. Fit ARIMA(2,0,0) (AR order increased based on PACF)
2. Generate new residuals
3. Run tests:
   - Ljung-Box: **p = 0.31** ✓ PASS
   - ACF Lag-1: **ρ₁ = 0.22** ✓ PASS (< 0.3 threshold)
   - ADF: **p = 0.02** ❌ FAIL (residuals non-stationary)
4. **Action:** Apply Differencing Adjustment
5. Fit ARIMA(2,1,0) instead
6. RMSE improves from 7.2 to 6.5 (+10%)

**Iteration 2**

1. Fit ARIMA(2,1,0)
2. Generate residuals
3. Run tests:
   - Ljung-Box: ✓
   - ACF Lag-1: ✓
   - ADF: **p = 0.18** ✓ PASS (now stationary)
   - Breusch-Pagan: **p = 0.003** ❌ FAIL (heteroscedasticity)
4. **Action:** Apply Transform Correction
5. Fit ARIMA(2,1,0) on log-transformed data
6. RMSE improves from 6.5 to 5.9 (+9%)

**Iteration 3**

1. Fit ARIMA(2,1,0) on log-transformed data
2. Generate residuals
3. Run tests:
   - Ljung-Box: ✓
   - ACF Lag-1: ✓
   - ADF: ✓
   - Breusch-Pagan: **p = 0.87** ✓ PASS (variance stabilized)
   - ARCH: **p = 0.24** ✓ PASS (no volatility clustering)
   - Exogenous Correlation: Residuals correlate with **advertising spend** (r=0.38) ❌ FAIL
4. **Action:** Apply Feature Addition
5. Re-fit model with advertising spend as exogenous variable
6. RMSE improves from 5.9 to 5.2 (+12%)

**Iteration 4**

1. Fit ARIMA(2,1,0)X with advertising (ARIMAX)
2. Generate residuals
3. Run tests:
   - Ljung-Box: ✓
   - ACF Lag-1: ✓
   - ADF: ✓
   - Breusch-Pagan: ✓
   - ARCH: ✓
   - Exogenous Correlation: **p = 0.42** ✓ PASS (no more exogenous correlations)
   - Shapiro-Wilk: **p = 0.003** ❌ FAIL (heavy tails)
4. **Action:** Apply Uncertainty Switch
5. Switch from parametric to conformal prediction intervals
6. RMSE unchanged (point forecast unaffected), but prediction intervals are now valid

**Iteration 5**

1. All 7 tests pass ✓
2. **STOP: Convergence achieved**

**Final Model:**
- ARIMAX(2,1,0) with advertising exogenous variable
- Conformal prediction intervals
- RMSE: 5.2 (39% improvement from baseline 8.5)

---

## Convergence Criteria

The iterative loop terminates when ANY of these conditions is met:

### 1. All Tests Pass
```
IF Ljung-Box.p > α AND
   ACF_lag1 < threshold AND
   ADF.p > α AND
   Breusch_Pagan.p > α AND
   ARCH.p > α AND
   Exog_Corr.p > α AND
   Shapiro_Wilk.p > α
THEN STOP
```

**Interpretation:** The residuals are white noise (independent, identically distributed). No further corrections needed.

### 2. No Improvement in RMSE

```
improvement = (RMSE_previous - RMSE_current) / RMSE_previous
IF improvement < threshold  (default: 1%)
THEN STOP
```

**Interpretation:** The last correction yielded minimal benefit. Further iterations unlikely to help. Prevents endless cycling on small corrections.

### 3. Repeated Correction

```
IF same_correction tried >= 2 times without RMSE improvement > threshold
THEN STOP
```

**Interpretation:** A correction (e.g., AR, GARCH) was applied, didn't help much, and the same test fails again. Indicates the correction doesn't address the root cause, or the issue is intrinsic to the data.

**Example:**
```
Iteration 2: Ljung-Box fails → AR correction → RMSE improves 2%
Iteration 3: Ljung-Box fails again → AR correction → RMSE improves 0.3%
STOP (AR not working, despite repeated attempts)
```

### 4. Maximum Iterations Reached

```
IF iteration >= max_iterations  (default: 10-15)
THEN STOP
```

**Interpretation:** Safety valve to prevent infinite loops or excessive computation. In practice, convergence typically happens in 3-6 iterations.

### Priority of Stopping Criteria

In practice, the algorithm checks in this order:
1. **All tests pass?** → STOP (success)
2. **Max iterations reached?** → STOP (timeout)
3. **Same correction repeated without benefit?** → STOP (no progress)
4. **RMSE improvement < threshold?** → STOP (diminishing returns)
5. **ELSE** → continue to next iteration

---

## Advanced Topics

### Handling Multiple Simultaneous Failures

What if multiple tests fail at the same iteration?

**Answer:** The priority ordering ensures only ONE correction is applied per iteration. The highest-priority failing test drives the correction.

```
Example:
Iteration N: Ljung-Box, ADF, Shapiro-Wilk all fail
→ Only Ljung-Box correction applied (highest priority)
→ Next iteration re-evaluates all three
```

This sequential, single-correction approach:
- Prevents over-correcting in one step
- Allows interaction effects to stabilize
- Makes diagnostics more interpretable

### Correction Interactions

Some corrections interact:

| Correction 1 | Correction 2 | Interaction |
|---|---|---|
| AR | GARCH | Often applied together; AR recovers mean structure, GARCH models variance |
| Transform | Feature Addition | Transform can change feature-residual correlations; may need to re-check after transform |
| Differencing | AR | Differencing changes mean structure; AR patterns may emerge/disappear |
| Feature Addition | Exogenous Correlation | Adding features often resolves remaining exogenous correlations |

The algorithm handles this by re-running all tests after each correction, capturing interactions naturally.

### When Diagnostics Fail to Converge

Occasionally, the iteration loop reaches max iterations without all tests passing. Common causes:

1. **Misspecified base model**
   - Example: Using ARIMA(1,0,0) for data requiring ARIMA(3,1,2)
   - Solution: Start with a better baseline (auto.arima, Prophet)

2. **Structural breaks**
   - Example: Demand shift due to market event
   - Solution: Segment data or use time-varying parameters

3. **Measurement error**
   - Example: Systematic bias in the data itself
   - Solution: Clean data or model the bias

4. **Insufficient data**
   - Example: 30 observations with complex seasonality
   - Solution: Aggregate to lower frequency or use informative priors

In these cases, DiagBoostTS still delivers the best model found so far, but users should investigate the underlying cause.

---

## Summary Table: Tests, Failures, and Corrections

| # | Test | Detects | Null Hypothesis | Failure Signal | Correction |
|---|---|---|---|---|---|
| 1 | Ljung-Box | Autocorrelation (multiple lags) | No autocorrelation | Low p-value | AR |
| 2 | ACF Lag-1 | First-order autocorrelation | ρ₁ = 0 | \|ρ₁\| > 0.3 | AR |
| 3 | ADF | Non-stationarity | Unit root present | High p-value | Differencing |
| 4 | Breusch-Pagan | Heteroscedasticity | Constant variance | Low p-value | Transform |
| 5 | ARCH | Volatility clustering | No ARCH effects | Low p-value | GARCH |
| 6 | Exog Corr | Unused exogenous info | No exog correlation | High correlation | Feature Addition |
| 7 | Shapiro-Wilk | Non-normality | Residuals normal | Low p-value | Uncertainty Switch |

---

## References and Further Reading

**Time Series Diagnostics:**
- Box, G. E., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). *Time Series Analysis: Forecasting and Control*. 5th Edition.
- Ljung, G. M., & Box, G. E. (1978). "On a measure of lack of fit in time series models." *Biometrika*, 65(2), 297-303.

**GARCH and Volatility:**
- Engle, R. F. (1982). "Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation." *Econometrica*, 50(4), 987-1007.

**Conformal Prediction:**
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.

**Heteroscedasticity Tests:**
- Breusch, T. S., & Pagan, A. R. (1979). "A simple test for heteroscedasticity and random coefficient variation." *Econometrica*, 47(5), 1287-1294.

**Normality Tests:**
- Shapiro, S. S., & Wilk, M. B. (1965). "An analysis of variance test for normality (complete samples)." *Biometrika*, 52(3-4), 591-611.
