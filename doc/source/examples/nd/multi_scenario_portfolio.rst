Multi-scenario portfolio optimization
=====================================

In this example, we optimize portfolio allocations across multiple market
scenarios and rebalancing horizons using a 3-dimensional variable and
batched 3-dimensional matrix multiplication (see :ref:`n-dimensional`).

Consider :math:`S = 4` market scenarios, :math:`N = 6` assets, and
:math:`T = 5` rebalancing horizons. For each scenario :math:`s`, the asset
return covariance follows a :math:`K = 3` factor model
:math:`\Sigma_s = F_s^T F_s + \mathrm{diag}(d_s)^2`, where
:math:`F_s \in \mathbf{R}^{K \times N}` and :math:`d_s \in \mathbf{R}_+^N`.
Representing the portfolio weights as a single 3-dimensional variable
:math:`W \in \mathbf{R}_+^{S \times N \times T}`, the factor exposures
for every scenario and horizon are computed in one batched product
:math:`F @ W \in \mathbf{R}^{S \times K \times T}`.

Given time-varying expected returns :math:`\mu \in \mathbf{R}^{S \times N \times T}`
and risk-aversion parameter :math:`\gamma > 0`, we solve

.. math::

   \begin{array}{ll}
   \mbox{maximize} & \displaystyle
       \frac{1}{ST} \sum_{s, i, t} \mu_{s, i, t} W_{s, i, t}
       - \frac{\gamma}{ST} \left( \|F @ W\|_F^2 + \|d \odot W\|_F^2 \right) \\
   \mbox{subject to}
       & \sum_{i=1}^N W_{s, i, t} = 1, \quad \forall s, t \\
       & 0 \leq W_{s, i, t} \leq 0.4, \quad \forall s, i, t \\
       & |W_{s, i, t+1} - W_{s, i, t}| \leq 0.15, \quad \forall s, i,\ t = 1, \ldots, T - 1.
   \end{array}

.. code:: python

   import cvxpy as cp
   import numpy as np

   rng = np.random.default_rng(42)

   # Dimensions: S scenarios, N assets, T rebalancing horizons, K risk factors
   S, N, T, K = 4, 6, 5, 3

   # Scenario-specific factor loadings (S, K, N), idiosyncratic stds (S, N, 1),
   # and time-varying expected returns (S, N, T)
   F = rng.normal(0.0, 0.12, size=(S, K, N))
   d = rng.uniform(0.05, 0.12, size=(S, N, 1))
   base_mu = 0.04 + 0.08 * rng.uniform(size=(S, N, 1))
   horizon_shift = 0.04 * np.sin(np.arange(N)[None, :, None] + np.arange(T)[None, None, :])
   mu = base_mu + horizon_shift

   # 3D decision variable: W[scenario, asset, horizon]
   W = cp.Variable((S, N, T), nonneg=True)

   # Batched 3D matrix multiplication: (S, K, N) @ (S, N, T) -> (S, K, T)
   factor_exposure = F @ W

   expected_return = cp.sum(cp.multiply(mu, W)) / (S * T)
   variance = (
       cp.sum_squares(factor_exposure) + cp.sum_squares(cp.multiply(d, W))
   ) / (S * T)

   risk_aversion = 2.5
   prob = cp.Problem(
       cp.Maximize(expected_return - risk_aversion * variance),
       [
           cp.sum(W, axis=1) == 1,
           W <= 0.4,
           cp.abs(W[:, :, 1:] - W[:, :, :-1]) <= 0.15,
       ],
   )
   prob.solve(solver=cp.CLARABEL)

   print("Status:", prob.status)
   print(f"Optimal risk-adjusted return: {prob.value:.6f}")
   print("Weights shape:", W.value.shape)
   print("Factor exposure shape:", factor_exposure.shape)
   print("Mean asset weights:", np.round(W.value.mean(axis=(0, 2)), 4))
   print(
       "Max budget constraint error:",
       f"{np.max(np.abs(W.value.sum(axis=1) - 1.0)):.2e}",
   )
   print(
       "Max step turnover:",
       round(float(np.max(np.abs(W.value[:, :, 1:] - W.value[:, :, :-1]))), 4),
   )

.. parsed-literal::

   Status: optimal
   Optimal risk-adjusted return: 0.099253
   Weights shape: (4, 6, 5)
   Factor exposure shape: (4, 3, 5)
   Mean asset weights: [0.1417 0.224  0.1948 0.1166 0.0479 0.275 ]
   Max budget constraint error: 2.22e-16
   Max step turnover: 0.15
