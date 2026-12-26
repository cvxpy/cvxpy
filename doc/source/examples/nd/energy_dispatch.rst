Multi-region energy dispatch
============================

In this example, we formulate a multi-region, multi-day hourly energy
dispatch problem using a 3-dimensional CVXPY variable. Rather than
flattening multi-indexed quantities into a single 1-dimensional vector, we
keep the natural ``(region, day, hour)`` axes and express costs,
capacities, ramping limits, and maintenance schedules directly with
broadcasting, slicing, and axis reductions (see :ref:`n-dimensional`).

Let :math:`g \in \mathbf{R}_+^{R \times D \times H}` denote the power
generated (in MW) across :math:`R = 3` regions, :math:`D = 4` days, and
:math:`H = 24` hours per day. Given hourly system demand
:math:`d \in \mathbf{R}^{D \times H}`, regional linear and quadratic
generation costs :math:`c_r, q_r > 0`, hourly capacity limits
:math:`\bar{g}_r`, ramping limits :math:`\Delta_r`, and daily energy
budgets :math:`B_r`, we solve

.. math::

   \begin{array}{ll}
   \mbox{minimize} & \displaystyle
       \sum_{r, d, h} \left( c_r g_{r, d, h} + q_r g_{r, d, h}^2 \right) \\
   \mbox{subject to}
       & \sum_{r=1}^R g_{r, d, h} \geq d_{d, h}, \quad \forall d, h \\
       & 0 \leq g_{r, d, h} \leq \bar{g}_r, \quad \forall r, d, h \\
       & \sum_{h=1}^H g_{r, d, h} \leq B_r, \quad \forall r, d \\
       & |g_{r, d, h+1} - g_{r, d, h}| \leq \Delta_r, \quad \forall r, d,\ h = 1, \ldots, H - 1 \\
       & g_{0, 2, 0:12} = 0,
   \end{array}

where the last constraint models a scheduled 12-hour maintenance window
for region 0 on day 2.

.. code:: python

   import cvxpy as cp
   import numpy as np

   # Problem dimensions: 3 regions, 4 days, 24 hours per day
   n_regions, n_days, n_hours = 3, 4, 24

   # Synthetic hourly demand across 4 days: shape (n_days, n_hours)
   hours = np.arange(n_hours)
   base_demand = 120.0 + 40.0 * np.sin((hours - 6) * np.pi / 12) ** 2
   day_scale = np.array([1.0, 1.05, 0.95, 0.85])[:, None]
   demand = day_scale * base_demand[None, :]

   # Regional parameters shaped for broadcasting to (n_regions, n_days, n_hours)
   linear_cost = np.array([30.0, 45.0, 65.0])[:, None, None]
   quad_cost = np.array([0.05, 0.08, 0.12])[:, None, None]
   capacity = np.array([90.0, 85.0, 80.0])[:, None, None]
   ramp_limit = np.array([15.0, 20.0, 30.0])[:, None, None]
   daily_budget = np.array([1800.0, 1600.0, 1400.0])[:, None]

   # 3D decision variable: gen[region, day, hour]
   gen = cp.Variable((n_regions, n_days, n_hours), nonneg=True)

   objective = cp.Minimize(
       cp.sum(cp.multiply(linear_cost, gen) + cp.multiply(quad_cost, cp.square(gen)))
   )
   constraints = [
       cp.sum(gen, axis=0) >= demand,
       gen <= capacity,
       cp.sum(gen, axis=2) <= daily_budget,
       cp.abs(gen[:, :, 1:] - gen[:, :, :-1]) <= ramp_limit,
       gen[0, 2, :12] == 0,
   ]

   prob = cp.Problem(objective, constraints)
   prob.solve(solver=cp.CLARABEL)

   print("Status:", prob.status)
   print(f"Optimal total cost: ${prob.value:,.2f}")
   print("Generation shape:", gen.value.shape)
   print("Total MWh by region:", np.round(gen.value.sum(axis=(1, 2)), 2))
   print("Total MWh by day:", np.round(gen.value.sum(axis=(0, 2)), 2))
   print("Max output during maintenance window:", np.max(np.abs(gen.value[0, 2, :12])))
   print(
       "Min hourly supply margin (supply - demand):",
       round(float(np.min(gen.value.sum(axis=0) - demand)), 6),
   )

.. parsed-literal::

   Status: optimal
   Optimal total cost: $563,911.65
   Generation shape: (3, 4, 24)
   Total MWh by region: [6255. 5816.  865.]
   Total MWh by day: [3360. 3528. 3192. 2856.]
   Max output during maintenance window: 0.0
   Min hourly supply margin (supply - demand): 0.0
