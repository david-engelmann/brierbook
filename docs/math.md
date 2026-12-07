# brierbook: Mathematical Specification

> Looking for the plain-English overview? See [../README.md](../README.md) or [how-it-works.md](./how-it-works.md).

### 1. Correlation-Discounted LMSR Consensus & Proper Settlement

On settled binary outcome $y_m \in \{0, 1\}$, judge residuals $r_{i,m} = p_{i,m} - y_m$ update online Welford co-moments shrunk toward zero across jointly observed markets $n_{ij}$:

$$\hat{\rho}_{ij} = \frac{n_{ij}}{n_{ij} + \kappa}\operatorname{corr}(r_i, r_j), \qquad \hat{\rho}_{ii} = 1$$

For active judges $i \in A$ with bankroll shares $u_i = B_i / \sum_{k \in A} B_k$:

$$w_i = \frac{B_i}{1 + \gamma \sum_{j \in A, j \ne i} \max(0, \hat{\rho}_{ij})}, \qquad N_{\text{eff}} = \frac{1}{\sum_{i, j \in A} u_i u_j \max(0, \hat{\rho}_{ij})}$$

When `use_cholesky=True`, `brierbook` instead solves the precision system $\Sigma_{\text{pos}} \tilde{w} = \mathbf{1}$ via Cholesky factorization (with automatic diagonal jitter fallback) so blocks of redundant clones collapse to unit collective precision before multiplying by bankroll $B_i$. Clipping forecasts to $[\epsilon, 1 - \epsilon]$ ($\epsilon = 10^{-6}$) with optional log-odds extremization $a > 0$:

$$\theta^* = a \cdot \frac{\sum_{i \in A} w_i \operatorname{logit}(p_i)}{\sum_{i \in A} w_i}, \qquad p_{\text{market}} = \sigma(\theta^*), \qquad C(q) = b \ln\!\big(e^{q_1/b} + e^{q_0/b}\big)$$

Upon `settle(market_id, y)`, each judge receives strictly proper score $s_i = -(p_i - y)^2$ (`"brier"`) or $s_i = y\ln p_i + (1-y)\ln(1-p_i)$ (`"log"`), updating wealth via $B_i \leftarrow \max\!\big(B_{\text{floor}},\, B_i \exp(\eta(s_i - \bar{s}))\big)$.

### 2. Prelec (2004) Bayesian Truth Serum (`score_bts`) and Witkowski and Parkes Robust BTS (`score_rbts`)

For $N$ judges endorsing discrete option $c_r \in \{0, \dots, K-1\}$ with peer predictions $y^r \in \Delta^{K-1}$:

$$\bar{x}_k = \frac{\#\{r : c_r = k\} + \epsilon}{N + K\epsilon}, \qquad \tilde{y}_k = \exp\!\left(\frac{1}{N}\sum_{r=1}^N \ln y^r_k\right), \qquad \bar{y}_k = \frac{\tilde{y}_k}{\sum_j \tilde{y}_j}$$

$$S^r = \ln\!\left(\frac{\bar{x}_{c_r}}{\bar{y}_{c_r}}\right) + \sum_{k=0}^{K-1} \bar{x}_k \ln\!\left(\frac{y^r_k}{\bar{x}_k}\right)$$

For small councils ($N \ge 3$), `score_rbts` pairs each agent $i$ with peer reference $j = (i + 1) \bmod N$ and peer predictor $k = (i + 2) \bmod N$, scoring predictions with a strictly proper quadratic rule against reference reports without large-sample asymptotic assumptions.

---
