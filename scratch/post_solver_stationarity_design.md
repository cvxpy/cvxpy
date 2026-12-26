# Post-solver stationarity design note

## Goal

Explore how stationarity can be evaluated from unpacked primal and dual values in the original problem space, following the work in #3418.

This note focuses on stationarity only. Duality gap remains a separate design question.

## Existing stationarity checks

The stationarity helper in `SolverTestHelper` (#2171) constructs the Lagrangian and evaluates its gradient using `.grad`.

One issue is how it handles implicit variable attributes. For example:

```python
x = cp.Variable(2, nonneg=True)
prob = cp.Problem(cp.Minimize(cp.sum_squares(x + 1)))
```

The existing checker accepts both `x = [0, 0]` and `x = [1, 1]` because the gradient is nonnegative at both points. However, only the first point is stationary.

The other question is whether `.grad` provides enough information for nonsmooth problems.

## Option A: Minimum-norm subgradient

Following the discussion in #3362, consider the distance from zero to the Lagrangian subdifferential, accounting for implicit variable domains:

$$
r(x)=\operatorname{dist}(0,\partial(L+\delta_D)(x)),
$$

where $L$ is the Lagrangian with the dual values fixed, $D$ is the implicit variable domain, and $\delta_D$ is its indicator function. Here the Lagrangian is assumed convex.

For a convex Lagrangian that is differentiable in a neighborhood of a feasible point, this becomes

$$
r(x)=\min_{v\in N_D(x)}\|\nabla L(x)+v\|_2.
$$

Pros:

* Covers smooth and nonsmooth convex stationarity under the same definition.
* Reduces to the gradient norm for smooth unrestricted problems.

Cons:

* `.grad` does not expose the full subdifferential.
* Computing the minimum-norm element may require additional optimization.
* The residual can be discontinuous near active boundaries.

## Option B: Projected-gradient residual

For differentiable problems, consider

$$
r_\alpha(x)=\frac{1}{\alpha}
\|x-\Pi_D(x-\alpha\nabla L(x))\|_2.
$$

For a closed convex domain $D$ and positive step size $\alpha$, the zero-residual condition is equivalent to smooth normal-cone stationarity.

At a feasible point, taking the limit as $\alpha$ approaches zero gives

$$
\lim_{\alpha\downarrow0}r_\alpha(x)
=\operatorname{dist}(0,\nabla L(x)+N_D(x)).
$$

This follows by taking the projection of the negative gradient onto the tangent cone in the limit and applying Moreau decomposition.

So the projected residual can be viewed as a continuous finite-step regularization of the smooth version of Option A, assuming the gradient is continuous. This may be useful near active boundaries, where the limiting residual can be discontinuous.

For nonnegative variables, the unit-step residual reduces to the norm of `minimum(x, g)` elementwise. This checks the same complementarity condition underlying #3495 for feasible primal-dual pairs, although the numerical residual is different.

Pros:

* Relatively inexpensive for simple variable domains.
* Continuous near active boundaries when the gradient is continuous.
* May be able to reuse existing projection methods.

Cons:

* Does not directly address nonsmooth expressions.
* A step-size convention has to be fixed.
* Projection may be unavailable for some variable attributes.

## Option C: Canonicalized problem stationarity

Another possibility is to evaluate stationarity in the canonicalized problem space.

This may avoid explicitly constructing subdifferentials, but I haven't explored this direction in detail yet. Including it here for completeness.

## Initial numerical checks

For the nonnegative least-squares example above:

| Step size | x = [0, 0] | x = [1, 1] | x = [0, 1] |
| --- | ---: | ---: | ---: |
| 1 | 0 | 1.4142 | 1 |
| 0.5 | 0 | 2.8284 | 2 |
| 0.25 | 0 | 5.6569 | 4 |
| 0.1 | 0 | 5.6569 | 4 |
| 0.01 | 0 | 5.6569 | 4 |

The results agree with the minimum-norm residual in the small-step limit.

I also compared the two residuals near the optimum of `minimize (x + 1)^2` subject to `x >= 0`.

| x | Projected residual (unit step) | Minimum-norm residual |
| --- | ---: | ---: |
| 1 | 1 | 4 |
| 0.1 | 0.1 | 2.2 |
| 0.01 | 0.01 | 2.02 |
| 1e-8 | 1e-8 | 2.00000002 |
| 0 | 0 | 0 |

The minimum-norm residual is discontinuous at the boundary, whereas the finite-step projected residual approaches zero continuously.

This seems relevant for post-solver checks since returned values may be close to an active boundary without being exactly on it.

## Nonsmooth expressions

I checked `.grad` for a few expressions at `x = 0`.

| Expression | `.grad` |
| --- | ---: |
| `abs(x)` | 0 |
| `abs(x) + 0.5*x` | 0.5 |
| `maximum(x, -x)` | 1 |
| `square(x)` | 0 |

Interestingly, `abs(x)` and `maximum(x, -x)` return different subgradients despite representing the same function.

Looking at the atom implementations, `abs._grad()` selects zero at the origin, whereas `maximum._grad()` selects the first maximizing argument when there is a tie.

Using `.grad` alone to approximate Option A could therefore make the stationarity verdict depend on how the user wrote the expression rather than on the function itself.

Also, checking whether `.grad` returns `None` does not establish differentiability.

It isn't clear to me how we could obtain a minimum-norm subgradient using the current interface without extending the derivative machinery.

## Variable projections

Looking at `Leaf.project()`, projections are already available for entrywise sign attributes, numeric bounds, and individual structural attributes such as diagonal, symmetric, PSD and NSD.

There are a few limitations:

* Combinations involving structural attributes may not have an available analytical projection.
* Expression-valued bounds may be skipped even with `strict=True`.
* Integer and boolean attributes are outside the continuous convex setting considered here.
* Expression domains are not necessarily captured by variable attributes.

We would need to establish which projections can be reused reliably.

## Current preference

I'm leaning towards exploring the projected-gradient residual for smooth problems first.

The main reason is its behavior near active boundaries, in addition to the possibility of reusing existing projections.

The minimum-norm formulation remains the more general definition, but a single selected subgradient is insufficient to evaluate it reliably.

## Open questions

* Would a smooth-only stationarity check be useful enough as a first pass, or should the nonsmooth formulation be settled first?
* Can differentiability be established reliably using the existing atom infrastructure?
* What norm, scaling and step-size convention should be used?
* How should implicit variable attributes and expression domains be handled?
* For nonsmooth problems, should the minimum-norm subgradient be computed jointly across variables?
* Should the diagnostic operate in the original or canonicalized problem space?

I think the residual definition and supported problem classes should be agreed on before deciding on an implementation or public API.

AI assistance was used in exploring the formulations and drafting this note.
