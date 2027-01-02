from cvxpy.reductions.dgp2dcp.canonicalizers.sum_canon import sum_canon


def quad_over_lin_canon(expr, args):
    numerator, _ = sum_canon(expr, [2 * args[0]])
    return numerator - args[1], []
