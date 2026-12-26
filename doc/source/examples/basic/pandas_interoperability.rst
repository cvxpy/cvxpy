..
   Copyright, the CVXPY authors

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

Using pandas with CVXPY
=======================

A workshop has 18 hours to make mugs, bowls, and plates. The data frame
contains each product's profit, the time needed to make one unit, and the
maximum quantity that can be sold. We choose production quantities to
maximize profit within those limits. This model allows fractional
quantities.

Install ``pandas`` alongside CVXPY to run the example. Use
``Series.to_numpy()`` to pass each numeric column to CVXPY in data-frame row
order. After solving, assign the solution array back to the same data frame
to preserve the product labels.

.. testcode:: pandas-interoperability
   :skipif: __import__("importlib.util").util.find_spec("pandas") is None

   import cvxpy as cp
   import pandas as pd

   products = pd.DataFrame(
       {
           "profit": [30, 40, 60],
           "hours": [1, 2, 4],
           "limit": [6, 4, 2],
       },
       index=pd.Index(["mugs", "bowls", "plates"], name="product"),
   )

   profit = products["profit"].to_numpy(dtype=float)
   hours = products["hours"].to_numpy(dtype=float)
   limit = products["limit"].to_numpy(dtype=float)

   units = cp.Variable(len(products), nonneg=True)
   problem = cp.Problem(cp.Maximize(profit @ units), [hours @ units <= 18, units <= limit])
   problem.solve(solver=cp.CLARABEL)
   if problem.status != cp.OPTIMAL:
       raise RuntimeError(f"Optimization ended with status {problem.status}")

   solution = products.assign(units=units.value)
   print(solution["units"].round(2).to_dict())
   print(f"Maximum profit {problem.value:.2f}")

.. testoutput:: pandas-interoperability
   :skipif: __import__("importlib.util").util.find_spec("pandas") is None

   {'mugs': 6.0, 'bowls': 4.0, 'plates': 1.0}
   Maximum profit 400.00

The result is a data frame with a new ``units`` column and the original
``product`` index. If you sort or filter the input before solving, use that
same order when attaching the solution.
