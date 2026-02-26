# DiagBoostTS: Mathematical Framework

**Iterative Diagnostic Boosting for Time Series Forecasting**

*Daniel Regalado, University of Miami*

---

## 1. Core Algorithm

### 1.1 Boosting Formulation

DiagBoostTS employs an iterative diagnostic boosting framework where the final forecast is expressed as:

```math
\hat{y}_t = \hat{y}^{(0)}_t + \sum_{i=1}^{M} c_i(t)
```

where:
- $\hat{y}^{(0)}_t$ is the base model prediction
- $c_i(t)$ is the correction term at iteration $i$
- $M$ is the total number of iterations

Each iteration $i$ follows a diagnostic cycle:

1. **Diagnose**: Apply the diagnostic battery to residuals $\varepsilon_i(t) = y_t - \hat{y}^{(i-1)}_t$
2. **Identify**: Determine which pathology (autocorrelation, non-normality, heteroscedasticity, etc.) fails the most tests
3. **Correct**: Apply targeted transformation or correction to address the identified pathology
4. **Accumulate**: Update prediction: $\hat{y}^{(i)}_t = \hat{y}^{(i-1)}_t + c_i(t)$

### 1.2 Convergence Criteria

The algorithm terminates when **either** condition is satisfied:

**Condition 1: Perfect Diagnostics**
All 7 diagnostic tests pass, indicating residuals are approximately white noise.

**Condition 2: Diminishing Returns**
The improvement metric falls below a threshold:

```math
\frac{\text{RMSE}^{(i-1)} - \text{RMSE}^{(i)}}{\text{RMSE}^{(i-1)}} < \tau
```

where $\tau$ is a user-defined threshold (typically $10^{-3}$).

---

## 2. Diagnostic Battery

DiagBoostTS diagnoses residuals using seven independent statistical tests. Each test targets a specific assumption about residual behavior.

### 2.1 Ljung-Box Test (Autocorrelation)

Tests the null hypothesis of no autocorrelation at specified lags $k = 1, 2, \ldots, K$.

```math
Q = n(n+2) \sum_{k=1}^{K} \frac{\rho^2_k}{n-k}
```

where:
- $n$ is the sample size
- $\rho_k = \frac{\sum_{t=k+1}^{n} \varepsilon_t \varepsilon_{t-k}}{\sum_{t=1}^{n} \varepsilon_t^2}$ is the sample autocorrelation at lag $k$

Under $H_0$: $Q \sim \chi^2_K$

**Interpretation**: Reject $H_0$ (test fails) if $Q > \chi^2_{K,\alpha}$, indicating significant autocorrelation requiring correction.

### 2.2 Shapiro-Wilk Test (Normality)

Tests whether residuals follow a normal distribution via the Shapiro-Wilk statistic:

```math
W = \frac{\left(\sum_{i=1}^{n} a_i \varepsilon_{(i)}\right)^2}{\sum_{i=1}^{n} (\varepsilon_i - \bar{\varepsilon})^2}
```

where:
- $\varepsilon_{(i)}$ are order statistics of residuals
- $a_i$ are coefficients from expected values of order statistics of standard normal variables
- Smaller $W$ indicates departure from normality

**Interpretation**: Reject $H_0$ at level $\alpha$ if $W < W_{\text{crit}}$, indicating non-normal residuals requiring transformation.

### 2.3 Augmented Dickey-Fuller Test (Stationarity)

Tests for unit roots via regression:

```math
\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^{p} \delta_i \Delta y_{t-i} + \varepsilon_t
```

where:
- $\Delta y_t = y_t - y_{t-1}$ is the first difference
- $H_0: \gamma = 0$ (unit root present, non-stationary)
- $H_A: \gamma < 0$ (stationary)

Test statistic: $t_\gamma = \frac{\hat{\gamma}}{\text{SE}(\hat{\gamma})}$ follows a non-standard Dickey-Fuller distribution.

**Interpretation**: Reject $H_0$ if $t_\gamma < t^*_\alpha$ (critical value), indicating stationarity. Fail to reject suggests non-stationarity requiring differencing.

### 2.4 Breusch-Pagan Test (Heteroscedasticity)

Tests for constant variance by regressing squared residuals on fitted values:

```math
\varepsilon^2_t = \alpha + \beta \hat{y}_t + u_t
```

LM statistic: $\text{BP} = n \cdot R^2$ where $R^2$ is from the auxiliary regression.

Under $H_0$ (homoscedasticity): $\text{BP} \sim \chi^2_1$

**Interpretation**: Reject $H_0$ if $\text{BP} > \chi^2_{1,\alpha}$, indicating heteroscedasticity requiring variance stabilization.

### 2.5 ARCH Test (Volatility Clustering)

Tests for conditional heteroscedasticity (ARCH effects) using a Lagrange Multiplier approach:

Regress squared residuals on lagged squared residuals:

```math
\varepsilon^2_t = \alpha_0 + \sum_{j=1}^{q} \alpha_j \varepsilon^2_{t-j} + u_t
```

LM statistic: $\text{ARCH} = n \cdot R^2$ from this regression.

Under $H_0$ (no ARCH): $\text{ARCH} \sim \chi^2_q$

**Interpretation**: Reject $H_0$ if $\text{ARCH} > \chi^2_{q,\alpha}$, indicating time-varying volatility requiring conditional heteroscedasticity modeling.

### 2.6 ACF Lag-1 Test (Serial Dependence)

Direct test of first-order autocorrelation:

```math
\rho_1 = \frac{\sum_{t=2}^{n} \varepsilon_t \varepsilon_{t-1}}{\sum_{t=1}^{n} \varepsilon_t^2}
```

Approximate 95% confidence band (under independence): $\pm 1.96/\sqrt{n}$

**Interpretation**: Test fails if $|\rho_1| > \text{threshold}$, indicating significant first-order dependence requiring autoregressive-style correction.

### 2.7 Exogenous Correlation Test (External Variable Influence)

Tests whether residuals retain correlation with exogenous features:

```math
\max_j \left| \text{cor}(\varepsilon_t, X_{j,t}) \right| > \text{threshold}
```

where $X_{j,t}$ is the $j$-th exogenous variable at time $t$.

**Interpretation**: Test fails if any exogenous variable shows correlation with residuals, indicating omitted variable bias or improper feature inclusion.

---

## 3. Fractional Differencing (Hosking 1981)

### 3.1 Motivation and Definition

Integer differencing (e.g., $\Delta y_t = y_t - y_{t-1}$ for $d=1$) is problematic for long-memory time series:
- It over-differences stationary series, destroying valuable autocorrelation structure
- It removes predictive information encoded in memory
- It creates spurious stationarity by removing trends that contain information

Fractional differencing applies the differencing operator with degree $d \in [0,1]$:

```math
(1-B)^d y_t = \sum_{k=0}^{\infty} \binom{d}{k} (-1)^k B^k y_t = \sum_{k=0}^{\infty} w_k y_{t-k}
```

where $B$ is the backshift operator ($B y_t = y_{t-1}$).

### 3.2 Weight Calculation

The fractional differencing weights are computed recursively:

```math
w_0 = 1
```

```math
w_k = -w_{k-1} \times \frac{d - k + 1}{k}, \quad k = 1, 2, 3, \ldots
```

This yields a series of weights $\{w_0, w_1, w_2, \ldots\}$ that decay exponentially. In practice, we truncate at some lag $K$ where $|w_K|$ is negligibly small.

### 3.3 Practical Implementation

For a time series $\{y_1, y_2, \ldots, y_n\}$, the fractionally differenced series is:

```math
y^{(d)}_t = \sum_{k=0}^{K} w_k y_{t-k}
```

where we discard the first $K$ observations due to insufficient history.

### 3.4 Optimal Degree Selection

The optimal differencing degree $d^*$ is determined by Augmented Dickey-Fuller testing:

```math
d^* = \arg\min_{d \in [0,1]} d \quad \text{s.t.} \quad \text{ADF-test rejects } H_0 \text{ at level } \alpha
```

**Intuition**: Find the minimum differencing degree that makes the series stationary. This preserves maximum memory while achieving stationarity.

---

## 4. Transformation Selection

### 4.1 Candidate Transformations

DiagBoostTS evaluates a grid of transformations:

1. **Identity**: $g(y) = y$
2. **Logarithm**: $g(y) = \ln(y)$ (requires $y > 0$)
3. **Square Root**: $g(y) = \sqrt{y}$ (requires $y \geq 0$)
4. **Box-Cox**: $g_\lambda(y) = \begin{cases} \frac{y^\lambda - 1}{\lambda} & \text{if } \lambda \neq 0 \\ \ln(y) & \text{if } \lambda = 0 \end{cases}$
5. **Yeo-Johnson**: Defined for both positive and negative values

### 4.2 Box-Cox Transformation Details

The Box-Cox family is parameterized by $\lambda$ and optimized via Maximum Likelihood Estimation:

```math
\hat{\lambda} = \arg\max_\lambda \left[ -\frac{n}{2} \ln\left(\frac{\text{SS}_\lambda}{n}\right) + (\lambda - 1) \sum_{t=1}^{n} \ln(y_t) \right]
```

where $\text{SS}_\lambda = \sum_{t=1}^{n} [g_\lambda(y_t) - \bar{g}_\lambda]^2$ is the sum of squared deviations.

**Properties**:
- When $\lambda = 1$: no transformation
- When $\lambda = 0.5$: square root transformation
- When $\lambda = 0$: log transformation
- Automatically stabilizes variance and induces normality

### 4.3 Selection Strategy: Time Series Cross-Validation

For each candidate transformation $g_k$:

1. Transform the series: $y^*_t = g_k(y_t)$
2. Fit a naive (baseline) forecaster on the transformed series
3. Compute RMSE on the validation set (in original scale)
4. Record: $\text{RMSE}_k$

Select the transformation minimizing RMSE:

```math
g^* = \arg\min_k \text{RMSE}_k
```

**Key**: Evaluation always occurs in the original scale to ensure comparability.

---

## 5. Conformal Prediction (Vovk, Gammerman & Shafer 2005)

### 5.1 Distribution-Free Prediction Intervals

Conformal prediction provides finite-sample coverage guarantees without assuming any distributional form for the data.

For a trained forecaster producing point prediction $\hat{y}$ and given confidence level $1 - \alpha$:

### 5.2 Nonconformity Scores

Define the nonconformity score as the residual:

```math
\gamma_t = |\varepsilon_t| = |y_t - \hat{y}_t|
```

On a held-out calibration set, compute all scores: $\{\gamma_1, \gamma_2, \ldots, \gamma_m\}$

### 5.3 Quantile Determination

Find the $q$-th order statistic:

```math
q = \left\lceil (m+1)(1-\alpha) \right\rceil
```

This is the $q$-th smallest value among nonconformity scores.

### 5.4 Prediction Interval

The conformal prediction interval for a new observation is:

```math
C(\mathbf{x}) = [\hat{y} - q, \hat{y} + q]
```

### 5.5 Coverage Guarantee

**Theorem (Vovk et al., 2005)**: Under exchangeability assumption,

```math
\mathbb{P}(Y \in C(\mathbf{x})) \geq 1 - \alpha
```

This holds in finite samples without any distributional assumptions, providing a rigorous uncertainty quantification.

---

## 6. Conformalized Quantile Regression (Romano, Patterson & Candes 2019)

### 6.1 Motivation for Asymmetric Intervals

Standard conformal prediction produces symmetric intervals around $\hat{y}$. For skewed residuals or asymmetric loss, tighter intervals are possible via quantile regression.

### 6.2 Quantile Regression Models

Train two separate quantile regression models:

```math
\hat{Q}_\tau(y | \mathbf{x}) = \arg\min_\beta \sum_{t=1}^{n} \rho_\tau(y_t - \mathbf{x}_t^\top \beta)
```

where $\rho_\tau(u) = (\tau - \mathbb{1}_{u<0}) u$ is the quantile loss and $\tau \in \{\alpha/2, 1-\alpha/2\}$.

This yields:
- Lower quantile predictor: $\hat{L}(\mathbf{x}) = \hat{Q}_{\alpha/2}(y|\mathbf{x})$
- Upper quantile predictor: $\hat{U}(\mathbf{x}) = \hat{Q}_{1-\alpha/2}(y|\mathbf{x})$

### 6.3 Conformal Calibration

On a held-out calibration set, compute nonconformity scores:

```math
\gamma_t = \max(L_t - y_t, y_t - U_t)
```

where $L_t$ and $U_t$ are predictions from the quantile models.

Find the $q$-th order statistic of scores, then adjust:

```math
L^{*} = L_t - q, \quad U^{*} = U_t + q
```

### 6.4 Coverage Guarantee with Asymmetry

The final interval $[L^*, U^*]$ maintains the coverage guarantee while being potentially tighter and asymmetric:

```math
\mathbb{P}(Y \in [L^*, U^*]) \geq 1 - \alpha
```

---

## 7. Model Confidence Set (Hansen, Lunde & Nason 2011)

### 7.1 Problem Setup

Given a set of candidate models $M^0 = \{1, 2, \ldots, K\}$ and a loss function $L_t(m)$ for model $m$ at time $t$.

**Goal**: Identify $M^* \subseteq M^0$ containing the superior models with confidence level $1-\alpha$.

### 7.2 Algorithm

**Step 0**: Set $M = M^0$ and $\bar{d}^2_{i,j} = \frac{1}{n}\sum_{t=1}^{n}(L_t(i) - L_t(j))^2$

**Repeat until convergence**:

1. **Compute Test Statistic**: For all $i,j \in M$,
   ```math
   t_{max} = \max_{i \neq j \in M} \sqrt{n} \frac{\bar{d}_{i,j}}{\hat{SE}(\bar{d}_{i,j})}
   ```

2. **Bootstrap Test**: Generate bootstrap samples to compute p-value under $H_0$: "all models in $M$ have equal predictive ability"

3. **Decision**:
   - If p-value $> \alpha$: stop, return $M^* = M$
   - If p-value $\leq \alpha$: remove worst model, $M \leftarrow M \setminus \{\text{argmax}_{i \in M} \bar{d}_{i,i^*}\}$

### 7.3 Properties

- **Finite-sample guarantee**: $(1-\alpha)$ confidence that all models in $M^*$ are statistically equivalent in predictive ability
- **Adaptive size**: Does not require pre-specification of number of superior models
- **Bootstrap-driven**: Accounts for dependence structure in time series

---

## 8. Ensemble Weighting

### 8.1 Inverse-RMSE Weighting

When multiple models from the Model Confidence Set have similar performance, ensemble them using inverse error weighting:

```math
w_i = \frac{1/\text{RMSE}_i}{\sum_{j=1}^{|M^*|} 1/\text{RMSE}_j}
```

The ensemble forecast is:

```math
\hat{y}^{\text{ensemble}}_t = \sum_{i=1}^{|M^*|} w_i \hat{y}_{i,t}
```

### 8.2 Diversity Requirement

Ensembling is only beneficial when models exhibit low residual correlation. Define the average residual correlation among models in $M^*$:

```math
\bar{\rho} = \frac{1}{|M^*|(|M^*|-1)/2} \sum_{i<j} \rho(\varepsilon_i, \varepsilon_j)
```

**Decision rule**:
- If $\bar{\rho} < 0.5$: **use ensemble** (models are sufficiently diverse)
- If $\bar{\rho} \geq 0.5$: **use single best model** (ensemble adds no value)

**Intuition**: Correlated errors mean ensemble members make similar mistakes; diversity is required for benefit.

---

## 9. Cross-Validation Strategy

DiagBoostTS implements multiple time series cross-validation schemes to respect temporal ordering and prevent future leakage.

### 9.1 Expanding Window

In each fold $k$:
- **Training set**: observations $\{1, 2, \ldots, t_k\}$ (grows)
- **Validation set**: observations $\{t_k + 1, t_k + 2, \ldots, t_k + h\}$ (fixed size $h$)

Train: fit model on training set.
Evaluate: compute loss on validation set.
Advance: $t_{k+1} = t_k + 1$

**Advantage**: Uses all available historical data, reducing parameter uncertainty over time.

### 9.2 Sliding Window

In each fold $k$:
- **Training set**: observations $\{t_k - w + 1, \ldots, t_k\}$ (fixed size $w$)
- **Validation set**: observations $\{t_k + 1, \ldots, t_k + h\}$ (fixed size $h$)

Train: fit model on fixed-size window.
Evaluate: compute loss on validation set.
Advance: $t_{k+1} = t_k + 1$

**Advantage**: Constant training set size; useful when recent data dominates (non-stationary regimes).

### 9.3 "Both" Strategy

Execute both expanding and sliding window schemes:
- Expanding window CV produces one performance estimate
- Sliding window CV produces another estimate
- Average or ensemble the results for robust evaluation

**Advantage**: Robust to different data characteristics (stationary vs. non-stationary).

### 9.4 Temporal Integrity

All schemes guarantee:
- **No future leakage**: Validation set always comes chronologically after training set
- **Realistic evaluation**: Models are evaluated on unseen future data
- **Preserved dependence**: Temporal structure and autocorrelation remain intact

---

## 10. References

Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model confidence set. *Econometric Reviews*, 30(2), 160–201.

Hosking, J. R. (1981). Fractional differencing. *Biometrika*, 68(1), 165–176.

Ljung, G. M., & Box, G. E. (1978). On a measure of lack of fit in time series models. *Biometrika*, 65(2), 297–303.

Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.

Royston, P. (1995). Remark AS R94: A remark on Algorithm AS 181: The W-test for normality. *Journal of the Royal Statistical Society*, 44(4), 547–551.

Romano, Y., Patterson, E., & Candes, E. (2019). Conformalized quantile regression. *Advances in Neural Information Processing Systems*, 32.

Said, S. E., & Dickey, D. A. (1984). Testing for unit roots in autoregressive-moving average models of unknown order. *Biometrika*, 71(3), 599–607.

Shapiro, S. S., & Wilk, M. B. (1965). An analysis of variance test for normality (complete samples). *Biometrika*, 52(3/4), 591–611.

Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer-Verlag.

---

## Document Metadata

- **Author**: Daniel Regalado
- **Institution**: University of Miami
- **Last Updated**: February 2026
- **Version**: 1.0
