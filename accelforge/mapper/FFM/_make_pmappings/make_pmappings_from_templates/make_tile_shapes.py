from enum import Enum
from functools import lru_cache
from math import ceil, prod
import copy
import re
import resource
import signal
from sympy.core.symbol import Symbol
import time
from typing import Callable, Counter, Optional
from sympy import Expr, Symbol, factorint, lambdify
from accelforge import util
from accelforge._accelerated_imports import np
from accelforge._accelerated_imports import pd
from accelforge.frontend import arch
from accelforge.frontend._workload_isl._symbolic import get_projection_expr
from accelforge.frontend.mapping.mapping import MappingNode
from accelforge.frontend.workload import Einsum
from accelforge.frontend.mapping import (
    Loop,
    Mapping,
    Temporal,
    Spatial,
    TensorHolder,
)
from accelforge.mapper.FFM._make_pmappings.pmapper_job import Job
from accelforge.mapper.FFM._pareto_df.df_convention import (
    SEP,
    col2commlatency,
    col2complatency,
    col2reservation,
    is_action_col,
    is_energy_col,
    is_objective_col,
    is_usage_col,
    is_latency_col,
    is_tensor_col,
    stride2col,
    initial2col,
    iterations2col,
)
from accelforge.mapper.FFM._pareto_df.pareto import makepareto_numpy
from accelforge.model._looptree.reuse.symbolic import PRINT_FORMULAS
from accelforge.frontend.mapper.metrics import Metrics
from accelforge.util._frozenset import fzs, oset
import math
import sympy
import symengine as se
from sympy.functions.elementary.miscellaneous import MinMaxBase as _MinMaxBase
from accelforge._accelerated_imports import numpy as np
from numbers import Number

from accelforge.mapper.FFM._make_pmappings.make_pmappings_from_templates.symbol_relations import (
    SymbolRelations,
)
from accelforge.model.run_model import (
    run_model,
)

import getpass

DEBUG = getpass.getuser() == "tanner" or PRINT_FORMULAS


# Sympy drops known-dominated terms from Maxes and Mins using two passes,
# a fast and a slow path. The fast path (copy-pasted below) handles all of
# our cases; the slow path isn't helpful for us and takes a long time. This
# may leave known-dominated terms in Min/Max expressions, but these won't
# affect correctness. Plus a result cache.
_is_connected_cache: dict = {}
_SENTINEL = object()


@classmethod
def _is_connected_cached(cls, x, y):
    key = (x, y)
    cached = _is_connected_cache.get(key, _SENTINEL)
    if cached is not _SENTINEL:
        return cached
    if x == y:
        result = True
    else:
        t, f, result = sympy.Max, sympy.Min, False
        for _ in range(2):
            for op in "><":
                try:
                    v = (x >= y) if op == ">" else (x <= y)
                except TypeError:
                    break
                if not v.is_Relational:
                    result = t if v else f
                    break
                t, f = f, t
                x, y = y, x
            if result is not False:
                break
            x, y = y, x
    if len(_is_connected_cache) >= 200_000:
        _is_connected_cache.clear()
    _is_connected_cache[key] = result
    return result


_MinMaxBase._is_connected = _is_connected_cached


class ComparisonResult(Enum):
    ALWAYS_GEQ_THAN_ZERO = "ALWAYS_GEQ_THAN_ZERO"
    ALWAYS_LEQ_THAN_ZERO = "ALWAYS_LEQ_THAN_ZERO"
    ALWAYS_EQUAL_TO_ZERO = "ALWAYS_EQUAL_TO_ZERO"
    UNKNOWN = "unknown"

    def __or__(self, other: "ComparisonResult"):
        if self == other:
            return self
        if self == ComparisonResult.ALWAYS_EQUAL_TO_ZERO:
            return other
        if other == ComparisonResult.ALWAYS_EQUAL_TO_ZERO:
            return self
        return ComparisonResult.UNKNOWN


@lru_cache(maxsize=10000)
def diff(f: Expr, s: Symbol):
    return sympy.diff(f, s)


@lru_cache(maxsize=10000)
def diff_geq_leq_zero(f: Expr, s: Symbol, bounds: tuple[tuple[Symbol, int, int], ...]):
    # Assume ceiling won't affect the sign of the derivative. Changing from positive to
    # zero or negative to zero is OK and does not count as changing the sign.
    # if isinstance(f, sympy.Expr):
    #     f = f.replace(
    #         lambda expr: expr.is_Function and expr.func == sympy.ceiling,
    #         lambda expr: expr.args[0],
    #     )
    if isinstance(f, sympy.Eq):
        return ComparisonResult.UNKNOWN

    return geq_leq_zero(diff(sympy.expand(f), s), bounds)


@lru_cache(maxsize=10000)
def function_range(f: Expr, s: Symbol, lo: int, hi: int):
    return sympy.calculus.util.function_range(f, s, domain=sympy.Interval(lo, hi))


def expr_replace(f: Expr, old: sympy.Function, new: Expr) -> Expr:
    return f.replace(
        lambda expr: expr.is_Function and expr.func == old,
        lambda expr: new,
    )


def partition_heaviside(f: Expr) -> tuple[Expr, ...]:
    if f.has(sympy.Heaviside):
        return expr_replace(f, sympy.Heaviside, 1), expr_replace(f, sympy.Heaviside, 0)
    return (f,)


# @lru_cache(maxsize=10000)
# def _get_function_range(
#     f: Expr,
#     check_symbols: tuple[Symbol, ...],
#     bounds: tuple[tuple[Symbol, int, int], ...],
#     return_min: bool,
# ) -> list:
#     if isinstance(f, sympy.Expr):
#         f = f.replace(
#             lambda expr: expr.is_Function and expr.func == sympy.ceiling,
#             lambda expr: expr.args[0],
#         )
#         fs = list(partition_heaviside(f))
#     else:
#         fs = [f]

#     if len(fs) > 1:
#         return [f3 for f2 in fs for f3 in _get_function_range(f2, check_symbols, bounds, return_min)]

#     f = fs[0]
#     check_symbol = check_symbols[0]
#     check_symbols = check_symbols[1:]
#     bounds = None
#     for s, lo, hi in bounds:
#         if s == check_symbol:
#             bounds = (s, lo, hi)
#             break
#     else:
#         raise ValueError(f"Symbol {check_symbol} not found in bounds")

#     f_range = sympy.calculus.util.function_range(f, check_symbol, domain=sympy.Interval(lo, hi))

#     if isinstance(f_range, sympy.FiniteSet):
#         return [f3 for f2 in f_range for f3 in _get_function_range(f2, check_symbols, bounds, return_min)]

#     target = f_range.left if return_min else f_range.right
#     return _get_function_range(target, check_symbols, bounds, return_min)


@lru_cache(maxsize=10000)
def _compare_to_zero(
    f: Expr,
    bounds: tuple[tuple[Symbol, int, int], ...],
    check_lt_zero: bool,
    terms_do_not_cross_zero: bool = False,
) -> bool:
    """
    Returns True if the function may possibly be less than zero or greater than zero.

    If check_lt_zero is True, then we're checking if the function may possibly be less
    than zero. Otherwise, we're checking if the function may possibly be greater than
    zero.

    If we can't tell, then conservatively return True.
    """
    f = f.doit()

    if isinstance(f, sympy.Expr):
        f = f.replace(
            lambda expr: expr.is_Function and expr.func == sympy.ceiling,
            lambda expr: expr.args[0],
        )
        fs = list(partition_heaviside(f))
    else:
        fs = [f]

    if len(fs) > 1:
        return any(_compare_to_zero(f2, bounds, check_lt_zero) for f2 in fs)

    f = fs[0]
    try:
        if check_lt_zero:
            # Less than zero anywhere == NOT geq zero everywhere
            return not f >= 0
        else:
            # Greater than zero anywhere == NOT leq zero everywhere
            return not f <= 0
    except TypeError:
        pass

    min_check, max_check = (any, all) if check_lt_zero else (all, any)
    if isinstance(f, sympy.Min):
        return min_check(
            _compare_to_zero(g, bounds, check_lt_zero, terms_do_not_cross_zero)
            for g in f.args
        )
    if isinstance(f, sympy.Max):
        return max_check(
            _compare_to_zero(g, bounds, check_lt_zero, terms_do_not_cross_zero)
            for g in f.args
        )

    # Tried this on one workload and had marginally faster speeds with choosing the
    # symbol that appears the least times. Also tried the symbol that appears the most
    # times and the symbol that appears first in the bounds list. They had equivalent
    # speeds, approx. 3% slower overall tile shape exploration than min.
    chosen_s = min(f.free_symbols, key=lambda s: (f.count(s), str(s)))
    for s, lo, hi in bounds:
        if s == chosen_s:
            break
    else:
        raise ValueError(f"Symbol {chosen_s} not found in bounds")

    try:
        f_range = function_range(f, s, lo, hi)
    except (NotImplementedError, TypeError):
        return True

    if isinstance(f_range, sympy.FiniteSet):
        return any(
            _compare_to_zero(f2, bounds, check_lt_zero, terms_do_not_cross_zero)
            for f2 in f_range
        )
    else:
        return _compare_to_zero(
            f_range.left if check_lt_zero else f_range.right,
            bounds,
            check_lt_zero,
            terms_do_not_cross_zero,
        )


@lru_cache(maxsize=10000)
def geq_leq_zero(
    f: Expr,
    bounds: tuple[tuple[Symbol, int, int], ...],
    terms_do_not_cross_zero: bool = False,
):
    if terms_do_not_cross_zero:
        # Try plugging in the min for everything and see if that works
        min_f = f.subs({s: lo for s, lo, hi in bounds})
        if min_f > 0:
            return ComparisonResult.ALWAYS_GEQ_THAN_ZERO
        if min_f < 0:
            return ComparisonResult.ALWAYS_LEQ_THAN_ZERO
        # Try plugging in the max for everything and see if that works
        max_f = f.subs({s: hi for s, lo, hi in bounds})
        if max_f > 0:
            return ComparisonResult.ALWAYS_GEQ_THAN_ZERO
        if max_f < 0:
            return ComparisonResult.ALWAYS_LEQ_THAN_ZERO

    # return geq_leq_than_zero(f, bounds)
    lt_zero = _compare_to_zero(
        f, bounds, check_lt_zero=True, terms_do_not_cross_zero=terms_do_not_cross_zero
    )
    if terms_do_not_cross_zero and lt_zero:
        return ComparisonResult.ALWAYS_LEQ_THAN_ZERO
    gt_zero = _compare_to_zero(
        f, bounds, check_lt_zero=False, terms_do_not_cross_zero=terms_do_not_cross_zero
    )
    if terms_do_not_cross_zero and gt_zero:
        return ComparisonResult.ALWAYS_GEQ_THAN_ZERO

    if lt_zero and gt_zero:
        return ComparisonResult.UNKNOWN
    if lt_zero and not gt_zero:
        return ComparisonResult.ALWAYS_LEQ_THAN_ZERO
    if gt_zero and not lt_zero:
        return ComparisonResult.ALWAYS_GEQ_THAN_ZERO
    return ComparisonResult.ALWAYS_EQUAL_TO_ZERO


def compile_dict(symbols, dictionary):
    def lambdify(key, value):
        x = util._lambdify_type_check(symbols, value)
        return x

    return {k: lambdify(symbols, v) for k, v in dictionary.items()}


class Goal:
    """
    X subset Y means that Y will block pruning for all cases that X will block pruning.

    - min is a subset of min_per_prime_factor is a subset of diff
    - max is a subset of max_per_prime_factor is a subset of diff

    If we're combining goals and they disagree, use the larger space.
    """

    def __init__(
        self,
        goal: str = None,
        max_value: Optional[float] = None,
        only_care_if_valid: bool = False,
        tolerance: float = 0,
        absolute_tolerance: float = 0,
    ):
        self.goal = goal
        self.max_value = max_value
        self.only_care_if_valid = only_care_if_valid
        self.tolerance: float = tolerance
        self.absolute_tolerance: float | None = absolute_tolerance

    def __or__(self, other: "Goal"):
        if self.goal is None:
            return copy.copy(other)
        if other.goal is None:
            return copy.copy(self)
        assert self.max_value == other.max_value
        assert self.only_care_if_valid == other.only_care_if_valid
        mv = self.max_value
        care = self.only_care_if_valid or other.only_care_if_valid
        tolerance = min(self.tolerance, other.tolerance)
        absolute_tolerance = min(self.absolute_tolerance, other.absolute_tolerance)
        kwargs = dict(
            max_value=mv,
            only_care_if_valid=care,
            tolerance=tolerance,
            absolute_tolerance=absolute_tolerance,
        )

        # If the goals are the same, space doesn't change
        if self.goal == other.goal:
            return Goal(self.goal, **kwargs)

        # min_per_prime_factor is a superset of min, so we can just keep the min_per_prime_factor goal
        if oset([self.goal, other.goal]) == oset(["min", "min_per_prime_factor"]):
            return Goal("min_per_prime_factor", **kwargs)

        # max_per_prime_factor is a superset of max, so we can just keep the max_per_prime_factor goal
        if oset([self.goal, other.goal]) == oset(["max", "max_per_prime_factor"]):
            return Goal("max_per_prime_factor", **kwargs)

        # Otherwise, there's a disagreement and the only space we're both in can be diff
        return Goal("diff", **kwargs)

    def __str__(self):
        return f"{self.goal} {self.max_value} {self.only_care_if_valid}"

    def __repr__(self):
        return f"Goal({self.goal}, {self.max_value}, {self.only_care_if_valid})"

    def __invert__(self):
        if self.goal == "min":
            return Goal(
                "max",
                self.max_value,
                self.only_care_if_valid,
                self.tolerance,
                self.absolute_tolerance,
            )
        elif self.goal == "max":
            return Goal(
                "min",
                self.max_value,
                self.only_care_if_valid,
                self.tolerance,
                self.absolute_tolerance,
            )
        elif self.goal == "min_per_prime_factor":
            raise ValueError("Can't invert min_per_prime_factor")
        elif self.goal == "max_per_prime_factor":
            raise ValueError("Can't invert max_per_prime_factor")
        else:
            return copy.copy(self)

    def __eq__(self, other: "Goal"):
        return (
            isinstance(other, Goal)
            and self.goal == other.goal
            and self.max_value == other.max_value
            and self.only_care_if_valid == other.only_care_if_valid
            and self.tolerance == other.tolerance
        )


class Objective:
    def __init__(
        self,
        name: str,
        formula: Expr | Number,
        max_value: float = None,
        symbols: list[str] = None,
        only_care_if_valid: bool = False,
        min_value: float = None,
        inclusive: bool = True,
        try_best_if_none_reaches_min: bool = False,
        terms_do_not_cross_zero: bool = False,
        tolerance: float = 0,
        absolute_tolerance: float = 0,
    ):
        if isinstance(formula, Number):
            formula = sympy.Number(formula)
        self.name: str = name
        self.formula: Expr = simplify(formula)
        self._symbols: list[str] = symbols
        self.max_value: float = max_value
        self.min_value: float = min_value
        self.only_care_if_valid: bool = only_care_if_valid
        if only_care_if_valid:
            assert max_value is not None or min_value is not None
        self.inclusive: bool = inclusive
        self.try_best_if_none_reaches_min: bool = try_best_if_none_reaches_min
        self.terms_do_not_cross_zero: bool = terms_do_not_cross_zero
        self.tolerance: float = tolerance
        self.absolute_tolerance: float = absolute_tolerance


def is_constant(f: Expr) -> bool:
    try:
        return f.is_constant()
    except ValueError:
        return all(is_constant(arg) for arg in f.args)


@lru_cache(maxsize=10000)
def _try_replace_single_term(
    t: Expr,
    symbols_enumerated: fzs[Symbol],
    bounds: tuple[tuple[Symbol, int, int], ...],
):
    goal = None
    if len(t.free_symbols & symbols_enumerated) == 1:
        s = min(t.free_symbols & symbols_enumerated, key=str)
        try:
            diff_result = diff_geq_leq_zero(t, s, bounds)
            if diff_result == ComparisonResult.ALWAYS_GEQ_THAN_ZERO:
                goal = Goal("min")
            elif diff_result == ComparisonResult.ALWAYS_LEQ_THAN_ZERO:
                goal = Goal("max")
            elif diff_result == ComparisonResult.UNKNOWN:
                goal = Goal("diff")
            elif diff_result == ComparisonResult.ALWAYS_EQUAL_TO_ZERO:
                pass
            else:
                raise ValueError(
                    f"Comparison result {diff_result} is not a valid comparison result"
                )
            return s, goal
        except (TypeError, ValueError):
            pass
    return t, None


def try_replace_single_term(
    t: Expr,
    symbols_enumerated: fzs[Symbol],
    bounds: tuple[tuple[Symbol, int, int], ...],
):
    return _try_replace_single_term(t, symbols_enumerated & t.free_symbols, bounds)


@lru_cache(maxsize=10000)
def _make_evalable_objectives_from_formula(
    f: Expr,
    symbols_enumerated: set[Symbol],
    bounds: tuple[tuple[Symbol, int, int], ...],
    tolerance: float,
    absolute_tolerance: float | None = None,
    terms_do_not_cross_zero: bool = False,
    outer_goal: str = "min",
) -> tuple[dict[Symbol, Goal], Counter[Symbol]]:
    goals: dict[Symbol, Goal] = {}

    def update_goal(symbol: Symbol, goal: Goal, **kwargs):
        if symbol in goals:
            goals[symbol] |= goal
        else:
            goals[symbol] = goal

    negate = False
    meddling_symbols = Counter()

    if not f.free_symbols & symbols_enumerated:
        return goals, meddling_symbols

    if f.free_symbols.issubset(symbols_enumerated):
        return {
            f: Goal(
                outer_goal, tolerance=tolerance, absolute_tolerance=absolute_tolerance
            )
        }, meddling_symbols

    # Formula isn't done -> don't do any rounding so errors don't stack
    tolerance = 0
    absolute_tolerance = 0

    def _try_replace_unknowns(t: Expr):
        replacements = {}
        for s in sorted(t.free_symbols - symbols_enumerated, key=str):
            if not affects_comparison(t, s, symbols_enumerated):
                replacements[s] = sympy.Integer(1)
        if replacements:
            t = t.xreplace(replacements)
        return t

    def _recombine_terms(terms: list[Expr], transform_terms: bool = True):
        no_relation = []
        others = {}
        for t in terms:
            if transform_terms:
                t = _try_replace_unknowns(t)
            try:
                if not t.free_symbols & symbols_enumerated:
                    continue
            except (TypeError, ValueError):
                pass
            if t.free_symbols.isdisjoint(symbols_enumerated):
                no_relation.append(t)
            else:
                others.setdefault(fzs(t.free_symbols - symbols_enumerated), []).append(
                    t
                )

        # Charge for symbols that differ between the terms, because getting rid of those
        # would let us do fewer partitions.
        for ot in others:
            for ot2 in others:
                meddlers = ot - ot2
                for s in meddlers:
                    meddling_symbols[s] += 1 / len(others) / len(meddlers)

        # If a symbol is in a term we don't currently care about AND enumerating the
        # symbol would bring that term in AND that term wouldn't be able to be merged
        # into another term, then this symbol is actively not meddling right now but
        # adding it in would result in meddling.
        for n in no_relation:
            for s in n.free_symbols:
                without_s = fzs(set(n.free_symbols) - {s})
                if without_s not in others:
                    meddling_symbols[s] -= 10

        # Try to re-join any others if we can to reduce the number of terms. However, if
        # this is going to lead us right back to where we started, then don't do it.
        chosen = []
        for ot in others.values():
            joined = type(f)(*ot)
            if joined != f:
                chosen.append(joined)
            else:
                chosen.extend(ot)

        return chosen

    # NOTE: Recombine terms will partition the formula into terms. It also drops unknown
    # terms from each of the given terms. We'll partition f(a,b,c,d) into a, b, c, d,
    # then we'll transform them into a1, b1, c1, d1, then we'll recombine them into
    # f(a1, b1, c1, d1). We must ensure that minimizing f(a1, b1, c1, d1) is the same as
    # minimizing f(a,b,c,d). Min and max: can't transform terms, because if a1 < b1 but
    # a > b, then it will mask which is biggest. Ceiling is OK because it's one term.
    # Add and mul are OK to transform if we're sure that minimizing a1 also minimizes a,
    # but for mul, we need to check the sign of terms, and if any signs are unknown, we
    # don't know if we're minimizing or maximizing.
    negate = False
    if isinstance(f, (sympy.Max, sympy.Min)):
        # We can't just break this up, simplfy, and put back together because we have no
        # guarantee, if we replace variables in the terms with constants, that the
        # result will be the same, because it may change which term is the long pole.
        terms = _recombine_terms(f.args, transform_terms=False)
    elif isinstance(f, (sympy.Add, sympy.ceiling)):
        # CAN break this up because if we can guarantee that for any settings of all the
        # unknown terms, then if one known term is lower, the sum is lower.
        terms = _recombine_terms(f.args)
    elif isinstance(f, sympy.Mul):
        # CAN break this up because if we can guarantee that for any settings of all the
        # unknown terms, then if one known term is lower, the sum is lower.
        terms = _recombine_terms(f.args)
        # If the formula is a product:
        # - Divide the max value by the constant factors
        # - For non-constant factors, if they're >1 then we can keep the max.
        #   Otherwise we have to drop it.
        for t in f.args:
            geq_result = geq_leq_zero(
                t, bounds, terms_do_not_cross_zero=terms_do_not_cross_zero
            )
            if geq_result == ComparisonResult.ALWAYS_LEQ_THAN_ZERO:
                negate = not negate
            elif geq_result == ComparisonResult.UNKNOWN:
                negate = None
                break
            elif geq_result == ComparisonResult.ALWAYS_GEQ_THAN_ZERO:
                pass
            elif geq_result == ComparisonResult.ALWAYS_EQUAL_TO_ZERO:
                pass
            else:
                raise ValueError(f"Comparison result {geq_result} is invalid")
    else:
        terms = [_try_replace_unknowns(f)]

    for term in terms:
        term, goal = try_replace_single_term(term, fzs(symbols_enumerated), bounds)
        if goal is not None:
            goal.tolerance = tolerance
            goal.absolute_tolerance = absolute_tolerance
            update_goal(term, goal)
            continue

        # Constant! Don't care
        if len(term.free_symbols & symbols_enumerated) == 0:
            continue

        if term.free_symbols.issubset(symbols_enumerated):
            update_goal(
                term,
                Goal("min", tolerance=tolerance, absolute_tolerance=absolute_tolerance),
            )
            continue

        # Don't recurse with the same formula. If we got here without simplifying it,
        # give up and mark everything "diff".
        if term == f:
            for symbol in sorted(term.free_symbols, key=str):
                update_goal(symbol, Goal("diff"))
        else:
            subgoals, sub_meddling_symbols = make_evalable_objectives_from_formula(
                term,
                symbols_enumerated,
                bounds,
                tolerance,
                absolute_tolerance,
                outer_goal="min",
            )
            meddling_symbols.update(sub_meddling_symbols)

            for subterm, subgoal in subgoals.items():
                if subterm in goals:
                    goals[subterm] |= subgoal
                else:
                    goals[subterm] = subgoal

    for k, v in goals.items():
        if negate is None or outer_goal == "diff":
            v.goal = "diff"
            continue
        # Flip min<->max if exactly one of {outer wants max, Mul has odd
        # number of always-negative factors} is true.
        if (outer_goal == "max") ^ bool(negate):
            goals[k] = ~v

    return goals, meddling_symbols


@lru_cache(maxsize=10000)
def _get_n_prime_factors(n: int) -> int:
    return len(factorint(n))


def make_evalable_objectives_from_formula(
    f: Expr,
    symbols_enumerated: set[Symbol],
    bounds: tuple[tuple[Symbol, int, int], ...],
    tolerance: float,
    absolute_tolerance: float | None = None,
    terms_do_not_cross_zero: bool = False,
    outer_goal: str = "min",
) -> dict[Symbol, Goal]:
    return _make_evalable_objectives_from_formula(
        f,
        fzs(symbols_enumerated & f.free_symbols),
        bounds,
        tolerance,
        absolute_tolerance,
        terms_do_not_cross_zero,
        outer_goal,
    )


@lru_cache(maxsize=10000)
def _factorize(n: int) -> np.ndarray:
    factors = []
    for i in range(1, math.ceil(n**0.5) + 1):
        if n % i == 0:
            factors.append(i)
            factors.append(math.ceil(n / i))
    return np.array(sorted(oset(factors)))


@lru_cache(maxsize=10000)
def _factorize_imperfect(n: int) -> np.ndarray:
    factors = []
    for i in range(1, math.ceil(n**0.5) + 1):
        factors.append(i)
        factors.append(math.ceil(n / i))
    return np.array(sorted(oset(factors)))


@lru_cache(maxsize=10000)
def get_possible_factor_sizes(
    outer_size: int, imperfect: bool, inner_size: int, coarseness: float = 1
) -> list[int]:
    # Int to protect from numpy overflows
    outer_size, inner_size = int(outer_size), int(inner_size)

    factors = set()
    n_tiles = set()

    def _try_admit(n: int) -> bool:
        if n > outer_size or n in factors:
            return False

        # This check: Avoid redundant tile shapes that lead to the same number of tiles,
        # which causes the same accesses (from same average shape) but worse latency &
        # memory usage (from worse long pole shape).
        cur_n_tiles = math.ceil(outer_size / n)
        if cur_n_tiles not in n_tiles:
            n_tiles.add(cur_n_tiles)
            # new_n calculation: Grab the smallest-possible tile shape that would get us
            # this number of tiles, which is the best (see above comment).
            new_n = math.ceil(outer_size / cur_n_tiles)
            factors.add(new_n)
        return True

    if imperfect:
        n = inner_size
        while n <= outer_size:
            # Force n to be a multiple of the inner size. ctrl-f for
            # IMPERFECT_OUTER_ONLY_ASSUMPTION. Note we also require that the enumeration
            # order is inner -> outer if we're doing imperfect.
            _try_admit(round(n / inner_size) * inner_size)
            n = n * coarseness if coarseness > 1 else n + inner_size

    # Do all the prime factors
    else:
        try_add = set(_factorize(math.ceil(outer_size / inner_size)) * inner_size)
        factors = set()
        prev = 0
        for f in sorted(try_add):
            if f >= prev * coarseness:
                factors.add(f)
                prev = f

    # One more in case coarseness jumped the max value
    _try_admit(outer_size)

    return np.array(sorted(factors))


def append_vector(matrix: np.ndarray, vector: np.ndarray):
    if matrix is None:
        return vector.reshape(-1, 1)
    a = np.repeat(matrix, vector.shape[0], axis=0)
    b = np.tile(vector.reshape(-1, 1), (matrix.shape[0], 1))
    max_val = max(np.max(a, initial=0), np.max(b, initial=0))
    min_val = min(np.min(a, initial=0), np.min(b, initial=0))
    assert min_val >= 0, f"min_val is {min_val}"
    assert max_val <= 2**64, f"max_val is {max_val}"
    if max_val >= 2**32:
        dtype = np.uint64
    elif max_val >= 2**16:
        dtype = np.uint32
    elif max_val >= 2**8:
        dtype = np.uint16
    else:
        dtype = np.uint8

    return np.concatenate((a.astype(dtype), b.astype(dtype)), axis=1)


@lru_cache(maxsize=10000)
def simplify(f: Expr):
    return sympy.expand(f)


def symbol2int(symbol: Symbol):
    return int(re.findall(r"(\d+)", symbol.name)[0])


@lru_cache(maxsize=10000)
def f_minus_other_f(f: Expr, symbols_enumerated: set[Symbol]):
    fs = {
        s: sympy.Symbol(f"{s}_2", positive=True) # NO integer=True. Ctrl-F SYMPY_BUG.
        for s in sorted(f.free_symbols & symbols_enumerated, key=str)
    }
    return f.xreplace(fs) - f > 0


@lru_cache(maxsize=10000)
def f_slash_other_f(f: Expr, symbols_enumerated: set[Symbol]):
    fs = {
        s: sympy.Symbol(f"{s}_2", positive=True) # NO integer=True. Ctrl-F SYMPY_BUG.
        for s in sorted(f.free_symbols & symbols_enumerated, key=str)
    }
    return f.xreplace(fs) / f > 1


# Values given to the symbols of f when looking for a witness in
# _has_witness_that_s_affects_comparison. Any positive integers would do, since a
# witness found at any values proves the result. Varied primes make it unlikely that
# terms cancel by accident at the chosen values, which would only make the search give
# up and leave the call to the symbolic check.
_WITNESS_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61)
_WITNESS_PRIMES += (67, 71, 73, 79, 83, 89, 97)

# How many sets of values to try before leaving the call to the symbolic check.
_WITNESS_TRIES = 6


def _prime(index: int) -> sympy.Integer:
    """Returns the prime at index in _WITNESS_PRIMES, wrapping around at the end."""
    return sympy.Integer(_WITNESS_PRIMES[index % len(_WITNESS_PRIMES)])


def _prime_values(symbols: list[Symbol], first: int) -> dict[Symbol, sympy.Integer]:
    """Gives the symbols consecutive primes from _WITNESS_PRIMES, starting at first."""
    return {symbol: _prime(first + i) for i, symbol in enumerate(symbols)}


def _exact_value(f: Expr, values: dict[Symbol, sympy.Integer]) -> Expr | None:
    """Returns f at the given values if the result is an exact rational number.

    Returns None when the result can't be compared exactly. That happens when f is
    undefined at these values (sympy raises on Max(2, zoo), for example, when a pole is
    inside a Max), or when the result is not rational (a square root, for example).
    """
    try:
        value = f.xreplace(values)
    except (TypeError, ValueError):
        return None
    return value if value.is_Rational else None


def _has_witness_that_s_affects_comparison(
    f: Expr, s: Symbol, symbols_enumerated: set[Symbol]
) -> bool:
    """Tries to show, without expanding, that affects_comparison returns True.

    affects_comparison(f, s, symbols_enumerated) returns True when s is still a free
    symbol after sympy.expand of both

        f(E_2) - f(E) > 0    and    f(E_2) / f(E) > 1,

    where f(E_2) is f with every enumerated symbol replaced by a new copy of it.
    Expanding is the slow part, so this function first looks for a witness: values of
    the symbols where changing only s changes f(E_2) - f(E), and values where changing
    only s changes f(E_2) / f(E).

    A witness proves the result for every input:

    1. expand() returns an expression with the same value, and an expression that does
       not contain s has the same value for any two values of s. So if the value
       changes when only s changes, s is a free symbol of the expanded expression.
    2. Neither relational can simplify to True or False, which would leave it with no
       free symbols. Both are False when E_2 equals E, so neither is always True.
       Swapping E and E_2 negates the difference and inverts the ratio, so if either
       one were always False, f(E_2) would equal f(E) at the witness values, and it
       doesn't.

    Values are computed exactly. Floats in f are first replaced by their exact rational
    value, so rounding can't make two values look different. This is where the answer
    can differ from the symbolic check: if expand() rounds a term in s to exactly
    zero, the symbolic check drops s and this function keeps it. Keeping a symbol is
    the safe direction, because it only means less pruning.

    Only positive integers are tried, so this returns False right away unless every
    symbol in f is positive. Otherwise a value might be outside a symbol's domain.

    Args:
        f: The formula being compared.
        s: The symbol that might affect the comparison.
        symbols_enumerated: The symbols that E and E_2 each have their own copy of.

    Returns:
        True if a witness was found, which means affects_comparison is True. False if
        none was found. False says nothing about s, and the symbolic check decides.
    """
    if not all(symbol.is_positive for symbol in f.free_symbols):
        return False

    floats = f.atoms(sympy.Float)
    if floats:
        f = f.xreplace({c: sympy.Rational(c) for c in floats})

    symbols = sorted(f.free_symbols, key=str)
    enumerated = [x for x in symbols if x in symbols_enumerated]
    shared = [x for x in symbols if x not in symbols_enumerated and x != s]

    difference_changes = False
    ratio_changes = False
    for attempt in range(_WITNESS_TRIES):
        # Each attempt starts E, E_2 and the shared symbols at a different place in
        # the list, and the offsets keep each enumerated symbol's values in E and E_2
        # apart. s gets one small and one large value, so that a term in s that only
        # wins a Max or Min (or changes a ceiling) at one end still shows up.
        values_e = _prime_values(enumerated, 5 * attempt + 2)
        values_e_2 = _prime_values(enumerated, 5 * attempt + 12)
        values_shared = _prime_values(shared, 5 * attempt + 7)
        s_1, s_2 = _prime(attempt), _prime(-1 - attempt)

        if s in symbols_enumerated:
            # E_2 has its own copy of s, so f(E_2) is the same for both values of s.
            f_e_2 = _exact_value(f, {**values_e_2, **values_shared})
            f_e_2_at_s_1 = f_e_2_at_s_2 = f_e_2
        else:
            f_e_2_at_s_1 = _exact_value(f, {**values_e_2, **values_shared, s: s_1})
            f_e_2_at_s_2 = _exact_value(f, {**values_e_2, **values_shared, s: s_2})
        f_e_at_s_1 = _exact_value(f, {**values_e, **values_shared, s: s_1})
        f_e_at_s_2 = _exact_value(f, {**values_e, **values_shared, s: s_2})

        values = (f_e_at_s_1, f_e_at_s_2, f_e_2_at_s_1, f_e_2_at_s_2)
        if any(value is None for value in values):
            continue

        if f_e_2_at_s_1 - f_e_at_s_1 != f_e_2_at_s_2 - f_e_at_s_2:
            difference_changes = True
        # The ratio needs every value to be positive. A zero would divide by zero, and
        # step 2 of the argument above only holds for positive values.
        if all(value > 0 for value in values):
            if f_e_2_at_s_1 / f_e_at_s_1 != f_e_2_at_s_2 / f_e_at_s_2:
                ratio_changes = True

        if difference_changes and ratio_changes:
            return True
    return False


@lru_cache(maxsize=10000)
def affects_comparison(f: Expr, s: Symbol, symbols_enumerated: set[Symbol]):
    if not isinstance(f, sympy.Expr):
        return False
    # A witness settles the common True case without expanding. Without one, the
    # symbolic check below decides.
    if _has_witness_that_s_affects_comparison(f, s, symbols_enumerated):
        return True
    delta = simplify(f_minus_other_f(f, symbols_enumerated))
    if s not in getattr(delta, "free_symbols", set()):
        return False
    delta2 = simplify(f_slash_other_f(f, symbols_enumerated))
    if s not in getattr(delta2, "free_symbols", set()):
        return False
    return True


def get_padded_choices(
    symbols_enumerated: list[Symbol],
    symbols_non_enumerated_set: set[Symbol],
    choices_enumerated: np.ndarray,
    what_tiles_symbol: SymbolRelations,
    minimize_formula: Expr = None,
    maximize_formula: Expr = None,
):
    # Choice padding rules (assuming minimizing formula; flip for maximizing):
    # - Iterate through not-yet-enumerated tile shapes in outer-to-inner ourder.
    # - If the formula doesn't depend on the tile shape, just use 1
    # - If minimizing the tile shape -> minimizing the formula, set it as small as
    #   possible, meaning equal to the next-innermost tile shape after it for the same
    #   rank variable (this requires that we do outer-to-inner because the
    #   next-innermost may be unknown).
    # - If minimizing the tile shape -> maximizing the formula, set it as large as
    #   possible, meaning the full rank shape.
    #   - NOTE: There may be some optimization opportunities if we set it to the
    #     next-outermost instead of the full shape, but that makes it difficult to just
    #     do outer to inner.
    # - If we can't tell, give up
    # - NOTE: This assumes that if we go outer-to-inner we'll hit known shapes, so we
    #   assert inner-to-outer enumeration order to make the innermost known.
    assert "inner_to_outer" in _TILE_SHAPE_ORDER, (
        f"get_padded_choices assumes inner-to-outer enumeration order; got "
        f"{_TILE_SHAPE_ORDER}"
    )

    if minimize_formula is not None and maximize_formula is not None:
        raise ValueError("Both minimize_formula and maximize_formula are not None")

    replace_order = what_tiles_symbol.tiling_order_outer_to_inner

    if minimize_formula is None and maximize_formula is None:
        replace_order = []

    formula = minimize_formula
    if formula is None and maximize_formula is not None:
        formula = -maximize_formula

    replace_order = [s for s in replace_order if s in symbols_non_enumerated_set]

    enum_index = {s: i for i, s in enumerate(symbols_enumerated)}
    choices_padded = {s: choices_enumerated[:, i] for s, i in enum_index.items()}

    substitutions = {}
    for s in replace_order:
        if s not in formula.free_symbols:
            continue
        # Need to find another symbol to substitute here
        diff = diff_geq_leq_zero(formula, s, what_tiles_symbol.bounds)
        # Smaller value -> smaller formula, so minimize
        if diff == ComparisonResult.ALWAYS_GEQ_THAN_ZERO:
            new_s = what_tiles_symbol.get_inner_tiles(s, value_if_fail=1)
        # Larger value -> smaller formula, so maximize
        elif diff == ComparisonResult.ALWAYS_LEQ_THAN_ZERO:
            new_s = what_tiles_symbol.get_max_size(s)
        # idk bro
        elif diff == ComparisonResult.UNKNOWN:
            raise ValueError(f"Can't tell if {s} is increasing or decreasing")
        else:
            new_s = 1
        formula = formula.xreplace({s: sympy.sympify(new_s)})
        substitutions[s] = new_s
        for k, v in substitutions.items():
            if v == s:
                substitutions[k] = new_s

    ones = np.ones(choices_enumerated.shape[0], choices_enumerated.dtype)
    choices_padded = {}

    for s in symbols_enumerated:
        choices_padded[s] = choices_enumerated[:, enum_index[s]]
    for s in symbols_non_enumerated_set:
        subs = substitutions.get(s, 1)
        if subs in choices_padded:
            choices_padded[s] = choices_padded[subs]
        else:
            choices_padded[s] = np.full(
                choices_enumerated.shape[0], subs, dtype=choices_enumerated.dtype
            )
    for k, v in choices_padded.items():
        assert isinstance(v, np.ndarray), f"{k} is not a numeric array: {v}"

    return choices_padded


def check_loops(
    symbols_enumerated: list[Symbol],
    choices_enumerated: np.ndarray,
    max_loop_check_groups: list[tuple[Number, list[Symbol]]],
    what_tiles_symbol: SymbolRelations,
):
    def known_or_int(x: Symbol | int):
        return isinstance(x, int) or isinstance(x, Symbol) and x in symbols_enumerated

    def get_size(x: Symbol | int):
        if isinstance(x, Symbol):
            return choices_enumerated[:, symbols_enumerated.index(x)]
        elif isinstance(x, int):
            return x
        raise TypeError(f"cannot get_size object of type: {type(x)}")

    def has_fanout(x: Symbol | int):
        # A loop exists iff the tile shape differs from the one just outside it. Only
        # count loops for which we can prove that here: if either tile shape is not
        # enumerated yet, the two may still be chosen equal, and guessing a size for
        # the un-enumerated one would prune choices that are still valid. Every group
        # is fully enumerated by the time enumeration finishes, so the count becomes
        # exact before we return any tile shapes.
        if isinstance(x, int):
            return False
        elif isinstance(x, Symbol):
            outer = what_tiles_symbol.get_outer_tiles(x)
            if not known_or_int(x) or not known_or_int(outer):
                return False
            return get_size(outer) != get_size(x)
        raise TypeError("cannot if has_fanout an object of type: {type(x)}")

    for limit, group in max_loop_check_groups:
        if len(group) <= limit:
            continue

        n = 0
        for g in group:
            n += has_fanout(g)

        if isinstance(n, np.ndarray):
            choices_enumerated = choices_enumerated[n <= limit]
        elif n > limit:
            choices_enumerated = choices_enumerated[0:0, :]

    return choices_enumerated


def coalesce_symbols(
    update_symbol2goal: Callable,
    symbols_enumerated: list[Symbol],
    symbol2goal: dict[Symbol, Goal],
    log_message: Callable,
    bounds: tuple[tuple[Symbol, int, int], ...],
):
    sym_enumerated_set = fzs(symbols_enumerated)
    new_symbol2goal = {}

    DEBUG and log_message("coalesce symbols", f"initial")
    for s, g in symbol2goal.items():
        DEBUG and log_message(f"\t{g.goal} {g.tolerance=} {g.absolute_tolerance=}: {s}")

    changed = True
    while changed:
        new_symbol2goal = {}

        def latest(s=None):
            if s is None:
                x = dict(symbol2goal)
                x.update(new_symbol2goal)
                return x
            return new_symbol2goal[s] if s in new_symbol2goal else symbol2goal[s]

        for formula, goal in list(symbol2goal.items()):
            # Not dependent on any enumerated symbols, so drop it
            if not formula.free_symbols & sym_enumerated_set:
                DEBUG and log_message(
                    "coalesce symbols", f"dropping constant: {formula}"
                )
                continue

            # It is an enumerated symbol, so just keep it
            if formula in symbols_enumerated:
                update_symbol2goal(formula, goal, new_symbol2goal)
                continue

            # If it's an equal, we can't do anything with it
            if isinstance(formula, sympy.Eq):
                update_symbol2goal(formula, goal, new_symbol2goal)
                continue

            # If it's a sum, remove any terms that are constant
            if isinstance(formula, sympy.Add):
                keep = []
                for term in formula.args:
                    if len(term.free_symbols) != 0:
                        keep.append(term)
                    else:
                        DEBUG and log_message(
                            "coalesce symbols", f"dropping constant: {term}"
                        )
                formula = type(formula)(*keep) if len(keep) > 1 else keep[0]

            # If it's a product, remove any terms that are constant
            if isinstance(formula, sympy.Mul):
                keep = []
                for term in formula.args:
                    if len(term.free_symbols) != 0:
                        keep.append(term)
                    else:
                        if term < 0:
                            goal = ~goal
                        DEBUG and log_message(
                            "coalesce symbols", f"dropping constant: {term}"
                        )
                formula = type(formula)(*keep) if len(keep) > 1 else keep[0]

            # If it's a function of a non-enumerated symbol or a symbol that we can't
            # compare and it won't affect comparisons, then we can drop it.

            # If it's a function of a non-enumerated symbol &
            for s in sorted(formula.free_symbols, key=str):
                if s in symbols_enumerated and latest().get(s, Goal()).goal != "diff":
                    continue

                if not affects_comparison(formula, s, sym_enumerated_set):
                    formula = formula.xreplace({s: sympy.Integer(1)})
                    DEBUG and log_message(
                        "coalesce symbols",
                        f"dropping non-comparable symbol that does not affect comparison {s}: {formula}",
                    )
                    continue
                else:
                    DEBUG and log_message(
                        "coalesce symbols",
                        f"keeping dropping symbol that affects comparison {s}: {formula}",
                    )

            # If there's only one symbol in the formula, we can try to replace it with
            # just the symbol.
            if len(formula.free_symbols & sym_enumerated_set) == 1:
                formula, new_goal = try_replace_single_term(
                    formula, sym_enumerated_set, bounds
                )
                if new_goal is not None:
                    new_goal.tolerance = 0
                    new_goal.absolute_tolerance = 0
                    DEBUG and log_message(
                        "coalesce symbols", f"replacing single term: {formula}"
                    )
                    update_symbol2goal(formula, new_goal, new_symbol2goal)

            # If we're a fraction and all of our symbols are in the denominator, replace
            # it with the reciprocal and change the goal
            if isinstance(formula, sympy.Mul):
                for term in formula.args:
                    if len(term.free_symbols) == 0:
                        continue
                    if isinstance(term, sympy.Pow) and term.args[1] == -1:
                        continue
                    break
                else:
                    DEBUG and log_message(
                        "coalesce symbols", f"replacing reciprocal: {formula}"
                    )
                    formula = 1 / formula
                    goal = ~goal
                    goal.tolerance = 0
                    goal.absolute_tolerance = 0

            # If a formula agrees entirely with other goals, then we can remove it
            disagrees = []
            for s in sorted(formula.free_symbols, key=str):
                g = latest(s).goal if s in latest() else None
                if g in ["min", "max"]:
                    DEBUG and log_message(
                        "coalesce symbols", f"checking agreement with {s} and goal {g}"
                    )
                    diff_result = diff_geq_leq_zero(formula, s, bounds)
                    if diff_result == ComparisonResult.ALWAYS_LEQ_THAN_ZERO:
                        this_goal = (~goal).goal
                        DEBUG and log_message(
                            "coalesce symbols", f"diff result for {s} <= 0"
                        )
                    elif diff_result == ComparisonResult.ALWAYS_GEQ_THAN_ZERO:
                        this_goal = (goal).goal
                        DEBUG and log_message(
                            "coalesce symbols", f"diff result for {s} >= 0"
                        )
                    elif diff_result == ComparisonResult.UNKNOWN:
                        DEBUG and log_message(
                            "coalesce symbols", f"diff result for {s} is unknown"
                        )
                        break
                    elif diff_result == ComparisonResult.ALWAYS_EQUAL_TO_ZERO:
                        DEBUG and log_message(
                            "coalesce symbols", f"diff result for {s} = 0"
                        )
                        this_goal = g  # Make it agree
                    else:
                        diff_geq_leq_zero(formula, s, bounds)
                        raise ValueError(
                            f"Comparison result {diff_result} is not a valid comparison result"
                        )
                    if g != this_goal:
                        disagrees.append(s)
                    continue
                break
            else:
                # We didn't break! This formula agrees with all other goals, so we can
                # remove it.
                DEBUG and log_message(
                    "coalesce symbols",
                    f"removing formula that agrees with all other goals: {formula}",
                )
                for s in disagrees:
                    DEBUG and log_message(
                        "coalesce symbols",
                        f"previous formula disagreed with {s}. Changing goal to diff",
                    )
                    update_symbol2goal(s, Goal("diff"), new_symbol2goal)
                continue
            DEBUG and log_message(
                "coalesce symbols",
                f"cannot change formula: {formula}",
            )
            update_symbol2goal(formula, goal, new_symbol2goal)

        changed = symbol2goal != new_symbol2goal
        symbol2goal = new_symbol2goal

    DEBUG and log_message("coalesce symbols", f"final")
    for s, g in symbol2goal.items():
        DEBUG and log_message(f"\t{g.goal} {g.tolerance=} {g.absolute_tolerance=}: {s}")

    return symbol2goal


_TILE_SHAPE_ORDER = "inner_to_outer_hybrid_complete_min_usage_formulas"


def grab_symbol(
    prev_symbol: Symbol,
    symbols_remaining: list[Symbol],
    what_tiles_symbol: "SymbolRelations",
    objectives: list[Objective],
    symbols_enumerated: list[Symbol],
    keep_symbols: list[Symbol],
    max_loop_check_groups: list[tuple[Number, list[Symbol]]],
    log_message: Callable,
    meddling_symbols: Counter[Symbol],
):
    strides = [s for s in symbols_remaining if what_tiles_symbol.is_stride(s)]
    if not strides:
        return symbols_remaining.pop(0)

    tile_shape_order = _TILE_SHAPE_ORDER

    if "inner_to_outer" in tile_shape_order:
        strides = strides[::-1]
        prev_tile = what_tiles_symbol.get_inner_tiles
        next_tile = what_tiles_symbol.get_outer_tiles
    elif "outer_to_inner" in tile_shape_order:
        prev_tile = what_tiles_symbol.get_outer_tiles
        next_tile = what_tiles_symbol.get_inner_tiles
    else:
        raise RuntimeError(f"BUG: invalid _TILE_SHAPE_ORDER: {_TILE_SHAPE_ORDER}")

    if "one_rv_at_a_time" in tile_shape_order:
        n = next_tile(prev_symbol, none_if_fail=True)
        if n is not None and n in symbols_remaining:
            symbols_remaining.remove(n)
            return n
        tile_shape_order = tile_shape_order.replace(
            "one_rv_at_a_time", "smallest_first"
        )

    enumerated_set = oset(symbols_enumerated)

    def _min_size(s):
        return 1 / what_tiles_symbol.get_max_size(s)

    def hybrid(s):
        keep = s in keep_symbols

        all_symbols = enumerated_set
        # Score for "meddling", which measures how many extra terms must be considered
        # because we have not yet enumerated this symbol. We'd like to enumerate (get
        # rid of unknowns for) symbols that are more meddling.
        score = meddling_symbols.get(s, 0)

        # Score for max_loop_check_groups partially resolved by this symbol
        tiles = what_tiles_symbol.get_outer_tiles(s, none_if_fail=True)
        tiled_by = what_tiles_symbol.get_inner_tiles(s, none_if_fail=True)
        for _, g in max_loop_check_groups:
            s_affects_group = s in g or tiled_by in g or tiles in g

            # If we affect the group and we haven't enumerated anything else in the
            # group, we'll need to keep this symbol for the current iteration.
            if s_affects_group and not (oset(g) & all_symbols):
                keep = True
                break

            # Otherwise, add score for nearing the completion of the group.
            remaining = oset(g) - all_symbols
            if s in remaining:
                score += 1 / len(remaining)

        # Score for tiling or being tiled by an unknown
        score_unknown = 0
        if isinstance(tiles, Symbol) and tiles not in enumerated_set:
            score_unknown -= 1
        if isinstance(tiled_by, Symbol) and tiled_by not in enumerated_set:
            score_unknown -= 1

        # Score for completing min usage formulas
        score_min_usage = float("inf")
        for o in objectives:
            if not o.min_value:
                continue
            if s in o._free_symbols:
                remaining_symbols = len(o._free_symbols - enumerated_set)
                score_min_usage = min(score_min_usage, remaining_symbols)

        # Score for bringing in an entirely-new formula. NOTE: This caused memory to
        # blow up for some workloads when the punishment was set higher.
        # NOTE: Disabled because it was causing memory blow-ups on some arches.
        # for o in objectives:
        #     if s in o._free_symbols and not o._free_symbols & enumerated_set:
        #         score_unknown -= .1

        return (
            -score_min_usage,  # Complete min usage formulas first
            -keep,  # Punish enumerating keep symbols because they're always diff
            score_unknown,  # Punish bringing in new formulas or unknowns
            score,  # Reward stopping-of-meddling
            _min_size(s),
        )

    def max_formulas(s):
        following = next_tile(s, none_if_fail=True)
        constrains_following = (
            isinstance(following, Symbol) and following not in keep_symbols
        )
        return (
            # Sum number of times it appears in all objectives
            sum(o._symbol_counts[s] for o in objectives) + 4**constrains_following,
            # Number of objectives that have this symbol
            len([o for o in objectives if s in o._free_symbols])
            + 4**constrains_following,
            # Minimize size
            _min_size(s),
        )

    def min_loops_to_track(s):
        max_f = prod(max_formulas(s))

        def n_groups(s2):
            return sum(1 for _, g in max_loop_check_groups if s2 in g) + (
                s2 in keep_symbols
            )

        x = 0
        while s is not None:
            x += n_groups(s)
            s = next_tile(s, none_if_fail=True)
        return (x, max_f)

    def _porp_of_formula(s):
        prev = next_tile(s, none_if_fail=True)
        n = 0
        for o in objectives:
            if s in o._free_symbols:
                n += 1 / len(o._free_symbols)
        constrains_prev = isinstance(prev, Symbol) and prev not in keep_symbols
        if constrains_prev:
            n += 1
        return n

    def porp_of_formulas(s):
        n = 0
        scale = 1
        cur = s
        while cur is not None and isinstance(cur, Symbol):
            n += _porp_of_formula(cur)
            break
            cur = next_tile(cur, none_if_fail=True)
            scale /= 2

        return n / what_tiles_symbol.get_max_size(s)  # (
        #     n,
        #     *max_formulas(s)
        # )

    def prod_others(s):
        return prod(max_formulas(s))

    if "smallest_first" in tile_shape_order:
        objective = _min_size
    elif "most_formulas_first" in tile_shape_order:
        objective = max_formulas
    elif "prod_others" in tile_shape_order:
        objective = prod_others
    elif tile_shape_order in ["inner_to_outer", "outer_to_inner"]:
        objective = lambda s: 1
    elif "porp_of_formulas" in tile_shape_order:
        objective = porp_of_formulas
    elif "min_loops_to_track" in tile_shape_order:
        objective = min_loops_to_track
    elif "hybrid" in tile_shape_order:
        objective = hybrid
    else:
        raise RuntimeError(f"BUG: invalid tile_shape_order: {tile_shape_order}")

    choice, best = 0, objective(strides[0])
    for i, s in enumerate(strides):
        prev = prev_tile(s, none_if_fail=True)
        if prev is not None and prev in symbols_remaining:
            # Haven't made the prerequisite tile shape yet, so skip this symbol
            continue
        value = objective(s)
        if value > best:
            best = value
            choice = i
    choice = symbols_remaining.index(strides[choice])
    DEBUG and log_message(
        "Selected symbol", f"{symbols_remaining[choice]} with priority {best}"
    )
    return symbols_remaining.pop(choice)


def get_tile_shape_choices(
    objectives: list[Objective],
    alt_objectives: list[Objective],
    symbols: list[Symbol],
    what_tiles_symbol: SymbolRelations,
    job: "Job",
    alt_objectives_first: bool,
    keep_symbols: list[Symbol] = (),
    max_loop_check_groups: list[tuple[Number, list[Symbol]]] = (),
):
    """
    Get the tile shape choices for the given objectives.

    Explaining objectives versus alt_objectives: A mapping is pruned if it can be
    concluded suboptimal EITHER by objectives OR alt_objectives. Usually objectives
    includes things like energy and latency, while alt_objectives includes action
    counts. We know that minimizing all action counts leads to minimum energy and
    latency, but often we can get better pruning by pruning using both sets of formulas.


    Parameters
    ----------
    objectives : list[Objective]
        The objectives for which to optimize.
    alt_objectives : list[Objective]
        A second set of objectives for which to optimize.
    symbols : list[Symbol]
        Symbols to pick
    what_tiles_symbol : SymbolRelations
        Which symbol(s) are tiling which others. Also includes direct numbers if any
        tile shapes are numeric.
    alt_objectives_first : bool
        Whether to prioritize alt objectives over objectives for pruning.
    job : Job
        The mapper job
    keep_symbols : list[Symbol]
        Symbols to keep all values for. Will not prune anything if they have different
        choices for these symbols.
    max_loop_check_groups : list[tuple[Number, list[Symbol]]]
        The groups of symbols to check for loops.
    """
    objectives = list(objectives)
    alt_objectives = list(alt_objectives)
    max_loop_check_groups = [g for g in max_loop_check_groups if g[0] < len(g[1])]

    import time

    symbols_enumerated: list[Symbol] = []
    choices_enumerated: np.ndarray = None
    symbols_remaining = list(symbols)
    meddling_symbols = Counter()

    symbol_to_loop = {}
    for n in job.mapping.nodes:
        if isinstance(n, Loop):
            if isinstance(n.tile_shape, Symbol):
                symbol_to_loop[n.tile_shape] = n

    def _symbol_is_imperfect(symbol):
        return bool(symbol_to_loop[symbol]._may_cause_imperfect)

    if any(_symbol_is_imperfect(s) for s in symbol_to_loop):
        assert "inner_to_outer" in _TILE_SHAPE_ORDER

    paretoed_by = []

    prev_time, start_time = time.time(), time.time()
    times = {}

    def time_end(s):
        nonlocal prev_time
        cur_time = time.time()
        times.setdefault(s, 0)
        times[s] += cur_time - prev_time
        prev_time = cur_time

    def log_message(message: str, *args: str):
        t = time.time() - prev_time
        s = "**" if t > 1 else ""
        job.stats.log_message(f"{s}{t:.2f}s: {message} {' '.join(args)}")
        if PRINT_FORMULAS:
            print(f"{time.time() - prev_time:.2f}s: {message} {' '.join(args)}")
        time_end(message)

    DEBUG and log_message("init")

    def eval_objective(
        formula: Expr | Objective,
        choices: np.ndarray,
        minimize_formula: Expr = None,
        maximize_formula: Expr = None,
    ):
        if isinstance(formula, Objective):
            formula = formula.formula
        if formula in symbols_enumerated:
            return choices[:, symbols_enumerated.index(formula)]

        padded_choices = get_padded_choices(
            symbols_enumerated=symbols_enumerated,
            symbols_non_enumerated_set=symbols_non_enumerated_set,
            choices_enumerated=choices,
            what_tiles_symbol=what_tiles_symbol,
            minimize_formula=minimize_formula,
            maximize_formula=maximize_formula,
        )
        return util._lambdify_type_check(symbols, formula)(
            **{str(k): v for k, v in padded_choices.items()},
        )

    # Precompute symbol counts and free symbols for each objective so that
    # grab_symbol doesn't need to call the expensive sympy subs().
    for o in objectives:
        o._free_symbols = o.formula.free_symbols
        o._symbol_counts = {s: o.formula.count(s) for s in symbols}

    last_stride_symbol = None  # track the last stride symbol to select next symbol
    symbol = None

    while symbols_remaining:
        for _ in range(5):
            DEBUG and log_message("")
        # ==============================================================================
        # Enumerate choices for a new symbol
        # ==============================================================================
        symbol = grab_symbol(
            last_stride_symbol,
            symbols_remaining,
            what_tiles_symbol,
            objectives,
            symbols_enumerated,
            keep_symbols,
            max_loop_check_groups,
            log_message,
            meddling_symbols,
        )
        meddling_symbols = Counter()  # Reset meddling symbols. It's updated later.

        choices = []
        if what_tiles_symbol.is_stride(symbol):
            last_stride_symbol = symbol
            inner_tiles = what_tiles_symbol.get_inner_tiles(symbol, none_if_fail=True)
            outer_tiles = what_tiles_symbol.get_outer_tiles(symbol, none_if_fail=True)

            # Figure out inner size and outer size
            if inner_tiles in symbols_enumerated:
                inner_tiles_type = "enumerated"
                inner_size = None
            elif isinstance(inner_tiles, int):
                inner_tiles_type = "set"
                inner_size = inner_tiles
            else:
                inner_tiles_type = "unknown"
                inner_size = 1

            if outer_tiles in symbols_enumerated:
                outer_tiles_type = "enumerated"
                outer_size = None
            elif isinstance(outer_tiles, int):
                outer_tiles_type = "set"
                outer_size = outer_tiles
            else:
                outer_tiles_type = "unknown"
                outer_size = what_tiles_symbol.get_max_size(outer_tiles)

            if inner_tiles_type == "enumerated" and outer_tiles_type == "enumerated":
                raise RuntimeError(
                    f"BUG: both inner, {inner_tiles}, and outer, {outer_tiles},"
                    f"tiles of {symbol} are enumerated (thus far: {symbols_enumerated})"
                )
            if inner_tiles_type == "unknown" and outer_tiles_type == "unknown":
                raise RuntimeError("BUG: both inner and outer tiles are unknown")

            symbol_imperfect = _symbol_is_imperfect(symbol)
            coarseness = job.ctx.spec_one_einsum.mapper.tiling_coarseness
            # Use inner size and outer size to generate choices
            if inner_tiles_type in oset(
                ["set", "unknown"]
            ) and outer_tiles_type in oset(
                [
                    "set",
                    "unknown",
                ]
            ):
                factors = get_possible_factor_sizes(
                    outer_size, symbol_imperfect, inner_size, coarseness
                )
                choices.append(append_vector(choices_enumerated, factors))
            elif inner_tiles_type == "enumerated":
                assert isinstance(outer_size, int)
                i = symbols_enumerated.index(inner_tiles)
                for inner_choice in np.unique(choices_enumerated[:, i]):
                    partition = choices_enumerated[
                        np.where(choices_enumerated[:, i] == inner_choice)
                    ]
                    factors = get_possible_factor_sizes(
                        outer_size, symbol_imperfect, inner_choice, coarseness
                    )
                    choices.append(append_vector(partition, factors))
            else:
                assert outer_tiles_type == "enumerated"
                assert isinstance(inner_size, int)
                i = symbols_enumerated.index(outer_tiles)
                for outer_choice in np.unique(choices_enumerated[:, i]):
                    partition = choices_enumerated[
                        np.where(choices_enumerated[:, i] == outer_choice)
                    ]
                    factors = get_possible_factor_sizes(
                        outer_choice, symbol_imperfect, inner_size, coarseness
                    )
                    choices.append(append_vector(partition, factors))
        elif what_tiles_symbol.is_initial_tile_shape(symbol):
            stride = what_tiles_symbol.get_stride(symbol)
            delta_choices = np.array(list(what_tiles_symbol.get_delta_choices(symbol)))

            outer_stride = what_tiles_symbol.get_outer_tiles(stride, none_if_fail=True)
            assert outer_stride is None or isinstance(
                outer_stride, int
            ), f"outer stride is symbol {outer_stride}"
            if outer_stride is None:
                outer_size = what_tiles_symbol.get_max_size(stride)
            else:
                outer_size = outer_stride

            if not stride in symbols_enumerated and not isinstance(stride, int):
                raise RuntimeError(
                    f"BUG: stride {stride} of initial tile shape "
                    f"{symbol} is neither enumerated nor a specified value"
                )

            if isinstance(stride, int):
                initial_choices = delta_choices + stride
                initial_choices = initial_choices[initial_choices <= outer_size]
                choices.append(append_vector(choices_enumerated, initial_choices))
            else:
                i = symbols_enumerated.index(stride)
                for stride_choice in np.unique(choices_enumerated[:, i]):
                    partition = choices_enumerated[
                        np.where(choices_enumerated[:, i] == stride_choice)
                    ]
                    initial_choices = delta_choices + stride_choice
                    initial_choices = initial_choices[initial_choices <= outer_size]
                    choices.append(append_vector(partition, initial_choices))
        else:
            raise RuntimeError(
                f"BUG: symbol {symbol} is neither stride nor initial tile shape"
            )

        prev_size = choices_enumerated.shape[0] if choices_enumerated is not None else 1
        choices_enumerated = np.concatenate(choices, axis=0)
        choices = None  # Let it be freed by the garbage collector
        job.stats.n_total_pmappings *= choices_enumerated.shape[0] / max(1, prev_size)
        symbols_enumerated.append(symbol)
        if DEBUG:
            loop = symbol_to_loop.get(symbol)
            ls = loop.compact_str() if loop is not None else ""
            DEBUG and log_message(
                "enumerate", f"{symbol}", f"size={choices_enumerated.shape[0]} {ls}"
            )

        # ==============================================================================
        # Max fused loops per rank check
        # ==============================================================================

        prev_size = choices_enumerated.shape[0]
        choices_enumerated = check_loops(
            symbols_enumerated,
            choices_enumerated,
            max_loop_check_groups,
            what_tiles_symbol,
        )
        job.stats.log_porp_pmappings_kept(
            f"max_fused_loops_or_max_per_rank_variable",
            choices_enumerated.shape[0] / max(1, prev_size),
        )
        DEBUG and log_message(
            "max_fused_loops_or_max_per_rank_variable",
            f"size {prev_size} -> {choices_enumerated.shape[0]}",
        )

        # Assume that optimizing for objectives and optimizing for alt_objectives will
        # yield the same results. Generally, alt_objectives will be the objective
        # function chosen by the user, while alt_objectives will be actions.

        # NOTE: DISABLED THE ABOVE. DOESN'T WORK. If total actions are the same
        # but per-component actions are different, then the latency may be different!!

        prune_by = [objectives]  # , alt_objectives]
        if alt_objectives_first:
            prune_by = prune_by[::-1]

        for i, cur_objectives in enumerate(prune_by):

            # There's diminishing returns with more sets of Pareto objectives, so only
            # attempt multiple sets if there's a lot of choices already and we really
            # need to control the number of choices.
            if i > 0 and len(choices_enumerated) < 1000000:
                break

            # ==========================================================================
            # Create initial Pareto-finding goals
            # ==========================================================================
            symbol2goal = {}

            def update_symbol2goal(
                symbol: Symbol, goal: Goal, s2g: dict[Symbol, Goal] = None
            ):
                if s2g is None:
                    s2g = symbol2goal
                if symbol in s2g:
                    s2g[symbol] |= goal
                else:
                    s2g[symbol] = goal

            # If we're a symbol and we will later make a loop outside of this one, then
            # we need to track this loop because the outer choices depend on this one.
            # In this case, having a smaller tile shape in each prime factor will yield
            # more tile shape choices in the future, so do min_per_prime_factor. If
            # we're doing imperfect, no need to consider prime factors, so just min. If
            # the symbol or the next one participates in max loop checking, then we need
            # to use diff because the whether a loop exists depends on whether this tile
            # shape exactly equals the one it tiles / is tiled by. The same logic
            # applies if an inner loop depends on us, except with max.
            pairs_have_eq = oset()

            # If a max fused loop check group is fully evaluated, we don't need to check
            # it
            known = lambda s: s in symbols_enumerated or not isinstance(s, Symbol)
            check = [
                g for _, g in max_loop_check_groups if not all(known(x) for x in g)
            ]

            for s in symbols_enumerated:
                direct_min_max = (
                    False
                    or _get_n_prime_factors(what_tiles_symbol.get_max_size(s)) == 1
                )
                tiles = what_tiles_symbol.get_outer_tiles(s, none_if_fail=True)
                tiled_by = what_tiles_symbol.get_inner_tiles(s, none_if_fail=True)

                append = "" if direct_min_max else "_per_prime_factor"
                if isinstance(tiles, Symbol) and tiles not in symbols_enumerated:
                    update_symbol2goal(s, Goal("min" + append))
                    # TODO: Study on whether the following line makes things
                    # faster. Doing "diff" no matter what may lead to less
                    # pruning BUT it's much faster to prune using "diff"s than
                    # "min"s.

                    # NOTE: If we turn off the following line, we need to make an
                    # additional update. If imperfect is enabled for some loops and not
                    # others, and we have a perfectly-factorized loop above one that
                    # introduces a residual, we'd need to minimize some ceiling formula
                    # (maybe ceil(outer_shape / current_shape)?) instead.
                    update_symbol2goal(s, Goal("diff"))
                if isinstance(tiled_by, Symbol) and tiled_by not in symbols_enumerated:
                    update_symbol2goal(s, Goal("max" + append))
                    # TODO: Study on whether the following line makes things
                    # faster. Doing "diff" no matter what may lead to less
                    # pruning BUT it's much faster to prune using "diff"s than
                    # "min"s.

                    # NOTE: If we turn off the following line, we need to make an
                    # additional update. If imperfect is enabled for some loops and not
                    # others, and we have a perfectly-factorized loop above one that
                    # introduces a residual, we'd need to minimize some ceiling formula
                    # (maybe ceil(outer_shape / current_shape)?) instead.
                    update_symbol2goal(s, Goal("diff"))

                for g in check:
                    # If this symbol != the one we tile, then a loop is added. Since
                    # we're running with a loop limit in this group, we need to track
                    # this one being == the outer as "good".
                    if s in g:
                        if known(tiles):
                            DEBUG and log_message(
                                f"{s=} is in group {g}. {tiles=} known; adding =="
                            )
                            pairs_have_eq.add(fzs((tiles, s)))
                        else:
                            DEBUG and log_message(
                                f"{s=} is in group {g}. {tiles=} unknown; diffing {s}"
                            )
                            update_symbol2goal(s, Goal("diff"))

                    # If the symbol tiled by us != this one, then a loop is added. Since
                    # we're running with a loop limit in this group, we need to track
                    # this one being == the inner as "good".
                    if tiled_by in g:
                        DEBUG and log_message(f"{tiled_by} is in group {g}")
                        if known(tiled_by):
                            DEBUG and log_message(
                                f"{tiled_by=} is in group {g}. {tiled_by=} known; adding =="
                            )
                            pairs_have_eq.add(fzs((tiled_by, s)))
                        else:
                            DEBUG and log_message(
                                f"{tiled_by=} is in group {g}. {tiled_by=} unknown; diffing"
                            )
                            update_symbol2goal(s, Goal("diff"))

            for pair in pairs_have_eq:
                a, b = tuple(pair)
                update_symbol2goal(sympy.Eq(a, b), Goal("max"))

            # If we need to keep this symbol, must preserve all choices for it
            for s in oset(symbols_enumerated) & oset(keep_symbols):
                update_symbol2goal(s, Goal("diff"))

            symbols_non_enumerated_set = oset(symbols) - oset(symbols_enumerated)
            sym_enumerated_set = oset(symbols_enumerated)

            if (
                job.ctx.spec_one_einsum.mapper._count_option_for_mapsapce_size_evaluation
                != ()
            ):
                DEBUG and log_message(
                    "Skipping because we're counting options for space size evaluation",
                    f"{choices_enumerated.shape[0]} -> 1",
                )
                choices_enumerated = choices_enumerated[:1, :]
                continue

            choices_enumerated_float = choices_enumerated.astype(util.NUMPY_FLOAT_TYPE)
            job.stats.n_evaluated_pmappings += choices_enumerated.shape[0]

            # ==========================================================================
            # Create functions to Pareto using objectives
            # ==========================================================================
            for objective in list(cur_objectives):
                DEBUG and log_message(
                    f"Checking objective", f"{objective.name}: {objective.formula}"
                )
                # ======================================================================
                # If there's a max value, then check for validity
                # ======================================================================
                complete = objective.formula.free_symbols.issubset(sym_enumerated_set)
                if objective.max_value is not None:
                    try:
                        # minimize_for_objective may raise a TypeError if there's
                        # unknown symbols
                        result = eval_objective(
                            objective.formula,
                            choices_enumerated_float,
                            minimize_formula=objective.formula,
                        )
                        if objective.inclusive:
                            valid = result <= objective.max_value
                        else:
                            valid = result < objective.max_value
                        if not isinstance(valid, np.ndarray):
                            valid = (
                                np.zeros(choices_enumerated.shape[0], dtype=bool)
                                + valid
                            )
                        choices_enumerated = choices_enumerated[valid]
                        choices_enumerated_float = choices_enumerated_float[valid]
                    except (TypeError, ValueError):
                        # Haven't done any pruning, so valid is the # of total choices
                        valid = [choices_enumerated.shape[0]]

                    porp = int(np.sum(valid)) / max(1, choices_enumerated.shape[0])
                    job.stats.log_porp_pmappings_kept(
                        f"{objective.name}",
                        int(np.sum(valid)) / max(1, prev_size),
                    )
                    DEBUG and log_message(
                        f"Valid check", f"{objective.name}", f"porp={porp:.2%}"
                    )

                if objective.min_value is not None:
                    try:
                        # minimize_for_objective may raise a TypeError if there's unknown
                        # symbols
                        result = eval_objective(
                            objective.formula,
                            choices_enumerated_float,
                            maximize_formula=objective.formula,
                        )
                        if objective.inclusive:
                            valid = result >= objective.min_value
                        else:
                            valid = result > objective.min_value
                        if not isinstance(valid, np.ndarray):
                            valid = (
                                np.zeros(choices_enumerated.shape[0], dtype=bool)
                                + valid
                            )

                        if not objective.try_best_if_none_reaches_min:
                            choices_enumerated = choices_enumerated[valid]
                            choices_enumerated_float = choices_enumerated_float[valid]
                        elif complete:
                            if valid.any():
                                choices_enumerated = choices_enumerated[valid]
                                choices_enumerated_float = choices_enumerated_float[
                                    valid
                                ]
                            else:
                                valid |= result == (
                                    result.max()
                                    if isinstance(result, np.ndarray)
                                    else result
                                )
                                choices_enumerated = choices_enumerated[valid]
                                choices_enumerated_float = choices_enumerated_float[
                                    valid
                                ]
                    except (TypeError, ValueError):
                        # Everyone valid (for counting purposes)
                        valid = [choices_enumerated.shape[0]]

                    porp = int(np.sum(valid)) / max(1, choices_enumerated.shape[0])
                    job.stats.log_porp_pmappings_kept(
                        f"{objective.name}",
                        int(np.sum(valid)) / max(1, prev_size),
                    )
                    DEBUG and log_message(
                        f"Valid check", f"{objective.name}", f"porp={porp:.2%}"
                    )

                if complete:
                    objective.max_value = None  # We don't care anymore
                    objective.min_value = None
                    if objective.only_care_if_valid:
                        cur_objectives.remove(objective)
                        DEBUG and log_message(
                            f"Removed {objective.name} because it is always valid"
                        )

            if not choices_enumerated.shape[0]:
                DEBUG and log_message(
                    "Skipping because we have no choices",
                    f"size {choices_enumerated.shape[0]}",
                )
                return np.array([]).reshape(-1, len(symbols))

            if choices_enumerated.shape[0] < 1000 and symbols_remaining:
                continue

            for objective in cur_objectives:
                # ======================================================================
                # If there's a max value, then check for validity
                # ======================================================================
                complete = objective.formula.free_symbols.issubset(sym_enumerated_set)
                prev_size = choices_enumerated.shape[0]

                DEBUG and log_message(
                    "Partitioning formula",
                    f"{objective.name} {objective.tolerance=} {objective.absolute_tolerance=}: {objective.formula}",
                )

                if objective.min_value is not None and objective.max_value is not None:
                    outer_goal = "diff"
                elif objective.min_value is not None:
                    outer_goal = "max"
                else:
                    outer_goal = "min"
                goals, ms = make_evalable_objectives_from_formula(
                    objective.formula,
                    sym_enumerated_set,
                    what_tiles_symbol.bounds,
                    objective.tolerance,
                    objective.absolute_tolerance,
                    objective.terms_do_not_cross_zero,
                    outer_goal=outer_goal,
                )
                meddling_symbols.update(ms)

                DEBUG and log_message(f"formula", f"{objective.formula}")
                for k, v in goals.items():
                    tolerance = v.tolerance
                    absolute_tolerance = v.absolute_tolerance
                    DEBUG and log_message(
                        "formula", f"\t -> {tolerance=} {absolute_tolerance=} {v}: {k}"
                    )

                for symbol, goal in goals.items():
                    update_symbol2goal(symbol, goal)

            if not choices_enumerated.shape[0]:
                return np.array([]).reshape(-1, len(symbols))

            # ==========================================================================
            # Coalesce symbols. This simplifies our tracked goals. It also breaks down
            # partially-unknown goals into fully-known and/or fully-unknown goals.
            # ==========================================================================
            symbol2goal = coalesce_symbols(
                symbols_enumerated=symbols_enumerated,
                symbol2goal=symbol2goal,
                update_symbol2goal=update_symbol2goal,
                log_message=log_message,
                bounds=what_tiles_symbol.bounds,
            )

            DEBUG and log_message("coalesce symbols", f"{symbol2goal}")

            paretoed_by_key = fzs((f, g.goal) for f, g in symbol2goal.items())
            if any(p.issubset(paretoed_by_key) for p in paretoed_by):
                job.stats.log_message(
                    "Skipping Pareto because we've already found a Pareto with these objectives."
                )
                continue
            paretoed_by.append(paretoed_by_key)

            objective_values = {}
            for formula, goal in list(symbol2goal.items()):
                objective_values[formula] = eval_objective(
                    formula, choices_enumerated_float
                )
                symbol2goal[formula] = goal
                DEBUG and log_message("eval", f"{goal.goal}", f"{formula}")

            if not objective_values:
                # Objective values don't depend on tile shapes
                choices_enumerated = choices_enumerated[:1, :]
                choices_enumerated_float = choices_enumerated_float[:1, :]

            elif not all(
                symbol2goal.get(s, None) == Goal("diff") for s in symbols_enumerated
            ):
                to_pareto = np.concatenate(
                    [v.reshape(-1, 1) for v in objective_values.values()], axis=1
                )
                DEBUG and log_message(
                    "Pareto", f"size {to_pareto.shape[0]}", "with objectives:"
                )
                for obj in cur_objectives:
                    DEBUG and log_message(f"\t{obj.name}: {obj.formula}")
                DEBUG and log_message(f"Enumerated symbols: {symbols_enumerated}")
                DEBUG and log_message("Formulas:")
                for formula, goal in symbol2goal.items():
                    DEBUG and log_message(
                        f"\t{goal.goal} {goal.tolerance=} {goal.absolute_tolerance=}: {formula}"
                    )

                drop_cols = []
                pareto_goals = []
                tolerances = []
                absolute_tolerances = []
                for i, (formula, goal) in enumerate(objective_values.items()):
                    goal = symbol2goal[formula]
                    if i not in drop_cols:
                        pareto_goals.append(goal.goal)
                        tolerances.append(goal.tolerance)
                        absolute_tolerances.append(goal.absolute_tolerance)
                to_pareto = to_pareto[
                    :, [i for i in range(to_pareto.shape[1]) if i not in drop_cols]
                ]
                keep = makepareto_numpy(
                    to_pareto,
                    pareto_goals,
                    dirty=True,
                    tolerances=tolerances,
                    absolute_tolerances=absolute_tolerances,
                )
                prev_size = choices_enumerated.shape[0]
                choices_enumerated = choices_enumerated[keep]
                job.stats.log_porp_pmappings_kept(
                    f"Pareto", int(np.sum(keep)) / choices_enumerated.shape[0]
                )
                DEBUG and log_message(
                    "pareto", f"size {prev_size} -> {choices_enumerated.shape[0]}"
                )

                # expected_shapes = {
                #     'stride0': 64,
                #     'stride1': 128,
                #     'stride2': 24,
                #     'stride3': 24,
                #     'stride4': 3,
                #     'stride5': 3,
                #     'stride6': 2,
                #     'stride7': 24,
                #     'stride8': 24,
                #     'stride9': 3,
                #     'stride12': 3,
                #     'stride13': 128,
                #     'stride14': 32
                # }
                # matched = np.ones(len(choices_enumerated), dtype=bool)
                # for i, s in enumerate(symbols_enumerated):
                #     s = str(s)
                #     if s in expected_shapes:
                #         cur_symbol = choices_enumerated[:, i]
                #         matched &= cur_symbol == expected_shapes[s]
                # assert np.sum(matched) > 0

    # ==================================================================================
    # Return the choices
    # ==================================================================================
    if choices_enumerated is not None:
        DEBUG and log_message(
            f"Returning choices", f"size {choices_enumerated.shape[0]}"
        )
    else:
        DEBUG and log_message(f"Returning no choices")
    t = time.time() - start_time
    if t > 60 and DEBUG:
        a = [
            f"Total time: {t:.2f}s",
            f"Pmapping: {job.mapping.compact_str()}",
        ]
        print("\n\t" + f"\n\t".join(a + job.stats.messages))

    # Rearrange in tile shape order
    if choices_enumerated is None:
        return np.array([])
    # choices_enumerated = choices_enumerated.astype(np.int64)
    return choices_enumerated[:, [symbols_enumerated.index(s) for s in symbols]]


def makesymbol(name: str):
    return Symbol(name, positive=True) # NO integer=True. Ctrl-F SYMPY_BUG.


def make_keep_symbols(pmapping: Mapping) -> set[Symbol]:
    keep_symbols = oset()
    for node in pmapping.nodes:
        if (isinstance(node, Loop) and node._fused) or (
            isinstance(node, Spatial) and node._shared_tensor_binding
        ):
            if isinstance(node.initial_tile_shape, Symbol):
                keep_symbols.add(node.initial_tile_shape)
            if isinstance(node.tile_shape, Symbol):
                keep_symbols.add(node.tile_shape)
    return keep_symbols


def get_rank_var_to_fused_loops(
    pmapping: Mapping, shape: dict[str, int]
) -> dict[str, list[Symbol]]:
    rank_var_to_fused_loops: dict[str, list[Symbol]] = {}
    for node in [n for n in pmapping.nodes if isinstance(n, Loop) and n._fused]:
        rank_var_to_fused_loops.setdefault(node.rank_variable, []).append(
            node.tile_shape
        )
    return rank_var_to_fused_loops


def set_last_tile_shape_to_one(pmapping):
    pmapping = pmapping.nodes

    rank_var_to_last_node = {}
    for node in pmapping:
        if isinstance(node, Temporal) or isinstance(node, Spatial):
            rank_var_to_last_node[node.rank_variable] = node

    for last_node in rank_var_to_last_node.values():
        last_node.initial_tile_shape = None
        last_node.tile_shape = 1


# This was made only so we could do some counting of the time.
def call_compiled_objective(f, *args):
    return f(*args)


def _clean_energy_columns(df: dict, metrics: Metrics):
    # The model outputs separated dynamic energy and leak energy because it's easier for
    # tile shape exploration. Combine them if needed and generate the total energy
    # column.
    if metrics.includes_energy():
        leak = df.pop("Total<SEP>leak_energy")
        dynamic = df.pop("Total<SEP>dynamic_energy")
        df["Total<SEP>energy"] = leak + dynamic
        if metrics & Metrics.LEAK_ENERGY:
            df["Total<SEP>leak_energy"] = leak
        if metrics & Metrics.DYNAMIC_ENERGY:
            df["Total<SEP>dynamic_energy"] = dynamic


def _calculate_iterations_and_rank_columns(
    pmapping: list[MappingNode], job: "Job", df: pd.DataFrame, shape: dict[str, int]
):
    loops = [n for n in pmapping if isinstance(n, Loop)]

    ranks_with_tile_pattern = job.ranks_with_tile_pattern

    # Some initial tile shapes are invalid
    for nloops, n in enumerate(loops):
        if not n._fused and not (isinstance(n, Spatial) and n._shared_tensor_binding):
            continue
        stride = n.tile_pattern.tile_shape
        initial = (
            n.tile_pattern.initial_tile_shape
            if n.tile_pattern.initial_tile_shape is not None
            else stride
        )
        outer_stride = job.ctx.rank_variable_bounds[n.rank_variable]
        outer_initial = job.ctx.rank_variable_bounds[n.rank_variable]
        for l in loops[:nloops]:
            if l.rank_variable == n.rank_variable:
                outer_stride = l.tile_shape
                outer_initial = l.initial_tile_shape
                if outer_initial is None:
                    outer_initial = outer_stride

        outer_initial = (
            df[outer_initial.name].astype(np.int64)
            if isinstance(outer_initial, Symbol)
            else outer_stride
        )

        rank_var_stride = (
            df[stride.name].astype(np.int64) if isinstance(stride, Symbol) else stride
        )
        rank_var_initial = (
            df[initial.name].astype(np.int64)
            if isinstance(initial, Symbol)
            else initial
        )

        # NOTE: The concept of having one "n_iterations" is precarious when imperfect
        # factorization in involved
        df[iterations2col(nloops)] = np.ceil(
            (outer_initial - rank_var_initial) / rank_var_stride + 1
        )
        # df[f"lower_iterations<SEP>{nloops}"] = outer_stride - rank_var_initial

        # Generate rank columns
        einsum: Einsum = job.ctx.spec_one_einsum.workload.einsums[job.ctx.einsum_name]
        for tensor_access in einsum.tensor_accesses:
            tensor = tensor_access.name
            projections = get_projection_expr(einsum, tensor)
            for rank, expr in projections.items():

                if (
                    ranks_with_tile_pattern is not None
                    and rank not in ranks_with_tile_pattern
                ):
                    continue

                free_symbols = tuple(sorted(expr.free_symbols, key=str))
                free_symbols_str = tuple(symbol.name for symbol in free_symbols)
                if n.rank_variable not in free_symbols_str:
                    continue

                rank_stride = expr.coeff(n.rank_variable) * rank_var_stride

                args = []
                for free_rank_var in free_symbols:
                    if free_rank_var.name == n.rank_variable:
                        args.append(rank_var_initial)
                    else:
                        args.append(shape[free_rank_var.name])
                rank_initial = lambdify(free_symbols, expr)(*args)

                df[stride2col(rank, nloops)] = rank_stride
                df[initial2col(rank, nloops)] = rank_initial


def _make_tile_shapes(job: "Job"):
    # We're going to convert the job into a list of symbols and objectives
    pmapping = job.mapping
    constraints = job.constraints
    constraints.set_loop_indices(pmapping.nodes)
    set_last_tile_shape_to_one(pmapping)
    t0 = time.time()
    (
        symbols,
        symbolic_df,
        per_memory_usage_df,
        usage_df,
        tensor2mapping,
        actions_df,
    ) = run_model(job)

    # Boundary: walk the symengine tree from run_model and build the
    # equivalent sympy tree. Much faster than sympy.sympify because we place
    # assumption-bearing sympy symbols directly (skipping the xreplace round-
    # trip) and build each unique sympy.Max/Min only once. `_refs` holds the
    # top-level values so id()s don't get reused before the caches die.
    _sp_syms = {s.name: s for s in symbols}
    _id_cache: dict = {}
    _refs: list = []
    _minmax_cache: dict = {}

    def _to_sp(v):
        t = type(v)
        if t is int or t is float:
            return v
        vid = id(v)
        if (cached := _id_cache.get(vid)) is not None:
            return cached
        if t is se.Symbol:
            r = _sp_syms.get(str(v)) or sympy.Symbol(str(v))
        elif t is se.Integer:
            r = sympy.Integer(int(v))
        elif t is se.Rational:
            r = sympy.Rational(int(v.p), int(v.q))
        elif t is se.Add:
            r = sympy.Add(*[_to_sp(a) for a in v.args])
        elif t is se.Mul:
            r = sympy.Mul(*[_to_sp(a) for a in v.args])
        elif t is se.Pow:
            r = sympy.Pow(*[_to_sp(a) for a in v.args])
        elif t is se.Max or t is se.Min:
            sp_args = tuple(sorted((_to_sp(a) for a in v.args), key=hash))
            cls = sympy.Max if t is se.Max else sympy.Min
            key = (cls, sp_args)
            r = _minmax_cache.get(key)
            if r is None:
                r = _minmax_cache[key] = cls(*sp_args)
        else:
            sp_v = v if isinstance(v, sympy.Basic) else sympy.sympify(v)
            subs = {
                s: _sp_syms[s.name]
                for s in sp_v.free_symbols
                if s.name in _sp_syms and s is not _sp_syms[s.name]
            }
            r = sp_v.xreplace(subs) if subs else sp_v
        _id_cache[vid] = r
        _refs.append(v)
        return r

    symbolic_df = {k: _to_sp(v) for k, v in symbolic_df.items()}
    per_memory_usage_df = {k: _to_sp(v) for k, v in per_memory_usage_df.items()}
    usage_df = {k: _to_sp(v) for k, v in usage_df.items()}
    actions_df = {k: _to_sp(v) for k, v in actions_df.items()}

    model_time = time.time() - t0
    shape = job.ctx.rank_variable_bounds
    what_tiles_symbol = SymbolRelations.from_pmapping_and_shape(
        pmapping,
        shape,
        job.ctx.initial_delta_choices,
    )
    keep_symbols = make_keep_symbols(pmapping)
    rank_var_to_fused_loops = get_rank_var_to_fused_loops(pmapping, shape)
    all_fused_loops = oset(sum(rank_var_to_fused_loops.values(), []))

    assert (
        Metrics.ACTIONS not in job.options.metrics
    ), "Actions are not yet supported as an optimization metric for the mapper."

    objectives = []

    # ==================================================================================
    # Loop bounds constraints. Put these before the other objectives so that hopefully
    # if 100% of the pmappings are pruned, then we're given the actual architecture
    # component that caused it and not the loop bound constraint.
    # ==================================================================================
    loops = [n for n in pmapping.nodes if isinstance(n, Loop)]
    for c in constraints.loop_bounds_constraints:
        min_value, max_value, inclusive = None, None, True
        is_product = "product" in c.constraint.operator
        operator = c.constraint.operator.replace("product", "")
        if operator in ["==", "<=", "<"]:
            max_value = c.constraint.value
        if operator in [">=", ">", "=="]:
            min_value = c.constraint.value
        if operator in ["<", ">"]:
            inclusive = False

        targets = []
        for i in c._target_loop_indices:
            n = loops[i]
            size = job.ctx.rank_variable_bounds[n.rank_variable]
            for l in loops[:i]:
                if l.rank_variable == n.rank_variable:
                    size = l.tile_shape
            targets.append(size / n.tile_shape)

        # targets = [loops[i]._calculated_n_iterations for i in c._target_loop_indices]
        if not targets:
            continue

        if is_product:
            targets = [sympy.Mul(*targets)]

        if max_value is None and min_value is not None:
            max_value = -min_value
            targets = [-target for target in targets]
            min_value = None

        for target in targets:
            objectives.append(
                Objective(
                    name=f"loop_bounds_{c.constraint}",
                    formula=target,
                    symbols=symbols,
                    only_care_if_valid=True,
                    max_value=max_value,
                    min_value=min_value,
                    inclusive=inclusive,
                    terms_do_not_cross_zero=True,
                )
            )

    # ==================================================================================
    # Memory usage and usage constraints.
    # ==================================================================================
    # Each resource's usage is its reservation at the first level other Einsums
    # can never share (the reservation with the most loops). Only that one gets
    # max_value=1: shallower reservation columns are running subsets of it.
    for k, v in {**per_memory_usage_df, **usage_df}.items():
        # If we only track for pmappings, we only care if it's valid. If we track for
        # all, we care about the value too.

        reservation = col2reservation(k)
        assert reservation is not None, f"invalid usage column {k}"
        resource = reservation.name

        only_care_if_valid = False
        if resource in job.tracking.memories_track_pmappings_only:
            only_care_if_valid = True

        # TODO: Update check to see if we may be sharing usage with other
        # pmappings in parallel/pipeline.
        if k in usage_df:
            only_care_if_valid = True

        tolerance = job.options.resource_usage_tolerance
        if job.options.metrics & Metrics.RESOURCE_USAGE:
            tolerance = job.options.objective_tolerance

        # Absolute error can sum across Einsums, so we need to divide by it here.
        # Relative error doesn't (x * (1 += 0.1) + y * (1 += 0.1) = (x + y) * (1 +- <=
        # 1.1)), so no divide needed. NOTE: Pruning using tolerance happens in exactly
        # two result-affecting places (a third is when there's dirty initial joining,
        # but that doesn't affect final results). Here, iff a formula is fully
        # evaluated, and in an outer call when packing these tile shapes into
        # PmappingDataFrame objects. There's no transformation of the values between
        # these steps, so error doesn't stack (it's just doing the same pruning, perhaps
        # with a different number of objectives).

        absolute_tolerance = tolerance
        if resource not in job.tracking.memories_track_pmappings_only:
            absolute_tolerance /= job.ctx.workload_n_einsums

        objectives.append(
            Objective(
                name=k,
                formula=v,
                symbols=symbols,
                only_care_if_valid=only_care_if_valid,
                max_value=1,
                terms_do_not_cross_zero=True,
                tolerance=tolerance,
                absolute_tolerance=absolute_tolerance,
            )
        )

    # ==================================================================================
    # Min usage constraints. Put this last because it has some try best if none reach
    # min logic.
    # ==================================================================================
    for (
        component_name,
        name,
    ), constraint in job.constraints.min_usage_constraints.items():
        n = f"{component_name} {name}"
        rcols = [(k, col2reservation(k)) for k in usage_df]
        matches = [r for r in rcols if r[1] is not None and r[1].name == n]
        assert matches, (
            f"min_usage constraint on {component_name} {name} matches no usage "
            f"column; have {sorted(usage_df)}"
        )
        objectives.append(
            Objective(
                name=f"min_usage_{component_name}_{name}",
                formula=usage_df[max(matches, key=lambda x: x[1].nloops)[0]],
                symbols=symbols,
                only_care_if_valid=True,
                min_value=constraint.min_usage,
                try_best_if_none_reaches_min=True,
                terms_do_not_cross_zero=True,
            )
        )

    is_copy = job.ctx.spec_one_einsum.workload.einsums[job.ctx.einsum_name].is_copy_operation
    for node in job.ctx.flattened_arch:
        if not isinstance(node, arch.Memory) or not node.min_usage or is_copy:
            continue
        usage_key = f"usage<SEP>memory<SEP>{node.name}"
        formula = {**per_memory_usage_df, **usage_df}.get(usage_key)
        if formula is None:
            continue
        objectives.append(
            Objective(
                name=f"min_usage_{node.name}",
                formula=formula,
                symbols=symbols,
                only_care_if_valid=True,
                min_value=node.min_usage,
                try_best_if_none_reaches_min=True,
                terms_do_not_cross_zero=True,
            )
        )

    # ==================================================================================
    # Other objectives.
    # ==================================================================================
    alt_objectives = list(objectives)

    # Set up two options for objectives. One way is for us to measure the overall
    # objectives so far. The other way is for us to minimize the number of actions,
    # which leads to minimum energy and latency. We'll use BOTH to optimize; if we can
    # conclude that a mapping has reduced latency and energy, grab it, and if we can
    # conclude it has lower action counts for all actions, it must have lower energy and
    # latency, so also grab it.
    n_total_objectives = 0

    # NOTE: Pruning using tolerance happens in exactly two places that affect results (a
    # third is when there's dirty initial joining, but that doesn't affect final
    # results). Here, iff a formula is fully evaluated, and in an outer call when
    # packing these tile shapes into PmappingDataFrame objects. There's no
    # transformation of the values between these steps, so error doesn't stack (it's
    # just doing the same pruning, perhaps with a different number of objectives).
    for k, v in symbolic_df.items():
        # Objectives (total latency, total energy)
        if is_objective_col(k):
            pass
        # Per-component latencies. Include as separate objectives since they may be
        # overlapped during joining
        elif col2complatency(k) is not None:
            pass
        # Descent/ascent latency columns are identical for all pmappings within a
        # compatibility
        elif col2commlatency(k) is not None:
            continue
        # Handled by reservations above
        elif col2reservation(k) is not None:
            continue
        # Reservation sizes for allocs&frees in joining. The same for all pmappings with
        # a compatibility, so ignore here
        elif is_tensor_col(k):
            continue
        # For model. Skip.
        elif (
            is_latency_col(k) or is_action_col(k) or is_energy_col(k) or is_usage_col(k)
        ):
            continue
        else:
            raise ValueError(
                f"Column {k} is not handled by the tile-shape search objective "
                f"selection. Add it above as an objective (pass) or not (continue)."
            )

        objectives.append(
            Objective(
                name=k,
                formula=v,
                symbols=symbols,
                terms_do_not_cross_zero=is_energy_col(k) or is_latency_col(k),
                tolerance=job.options.objective_tolerance,
            )
        )
        n_total_objectives += 1

    for k, v in actions_df.items():
        alt_objectives.append(
            Objective(
                name=k,
                formula=v,
                symbols=symbols,
                terms_do_not_cross_zero=True,
                tolerance=job.options.objective_tolerance,
            )
        )

    rank2symbols = {}
    spatial_symbol_groups = (
        {}
    )  # lists of the tile shape symbols of loops that map to the same arch fanout
    for node in pmapping.nodes:
        if isinstance(node, (Temporal, Spatial)):
            if node.tile_shape in symbols:
                rank2symbols.setdefault(node.rank_variable, []).append(node.tile_shape)
        if isinstance(node, Spatial):
            key = (node.name, node.component)
            spatial_symbol_groups[key] = spatial_symbol_groups.get(key, []) + [
                node.tile_shape
            ]

    max_loop_check_groups = [
        (job.ctx.spec_one_einsum.mapper.max_fused_loops, all_fused_loops),
        *[
            (job.ctx.spec_one_einsum.mapper.max_fused_loops_per_rank_variable, x)
            for x in rank_var_to_fused_loops.values()
        ],
    ]
    max_loop_check_groups = [g for g in max_loop_check_groups if g[1]]

    max_loop_check_groups += [
        (job.ctx.spec_one_einsum.mapper.max_loops_per_spatial_dimension, spatial_group)
        for spatial_group in spatial_symbol_groups.values()
    ]

    alt_objectives_first = n_total_objectives > 1
    choices_enumerated = get_tile_shape_choices(
        objectives=objectives,
        symbols=symbols,
        alt_objectives=alt_objectives,
        what_tiles_symbol=what_tiles_symbol,
        job=job,
        keep_symbols=keep_symbols,
        max_loop_check_groups=max_loop_check_groups,
        alt_objectives_first=alt_objectives_first,
    )

    try:
        compiled_df = compile_dict(symbols, symbolic_df)
        compiled_per_memory_usage_df = compile_dict(symbols, per_memory_usage_df)
        compiled_usage_df = compile_dict(symbols, usage_df)
    except Exception as e:
        print("Compilation failed for this mapping:")
        for node in pmapping.nodes:
            if hasattr(node, "compact_str"):
                print(node.compact_str())
        print(symbolic_df)
        e.add_note("Compilation failed")
        raise

    choices_float = choices_enumerated.astype(util.NUMPY_FLOAT_TYPE)
    # choices_float = np.tile(choices_float, (1000000, 1))
    # choices_enumerated = np.tile(choices_enumerated, (1000000, 1))

    df = {}
    for i, symbol in enumerate(symbols):
        df[symbol.name] = choices_enumerated[:, i]

    t0 = time.time()
    for key in compiled_df:
        df[key] = call_compiled_objective(compiled_df[key], *choices_float.T)
        if is_latency_col(key):
            val = [df[key]] if isinstance(df[key], Number) else df[key]
            if any(l < 0 for l in val):
                raise ValueError(f"Negative latency for {key}: {val}")
        if is_energy_col(key):
            arr = df[key]
            if isinstance(arr, Number):
                if arr < 0:
                    raise ValueError(f"Negative energy for {key}: {arr}")
            else:
                neg_mask = arr < 0
                if neg_mask.any():
                    # Allow tiny negatives from float32 precision loss:
                    # check that negatives are negligible relative to max.
                    max_abs = np.max(np.abs(arr))
                    if max_abs == 0 or (arr[neg_mask] / max_abs > -1e-4).all():
                        df[key] = np.maximum(arr, 0)
                    else:
                        raise ValueError(f"Negative energy for {key}: {arr[neg_mask]}")

    # They come out separated from the model because it's easier for tile shape
    # exploration to handle. Now combine them back together.
    _clean_energy_columns(df, job.options.metrics)
    _calculate_iterations_and_rank_columns(pmapping.nodes, job, df, shape)

    try:
        df = pd.DataFrame(df, columns=df.keys())
    except ValueError as e:
        df = pd.DataFrame(df, columns=df.keys(), index=[0])
    assert not df.isna().any().any()

    energy_cols = [c for c in df.columns if is_energy_col(c)]
    if (df[energy_cols] < 0).any(axis=None):
        for col in energy_cols:
            series = df[col]
            neg_mask = series < 0
            if neg_mask.any():
                # FP errors can make small negative values, so if they're indeed small,
                # clip to zero.
                max_abs = series.abs().max()
                if max_abs > 0 and (series / series.abs().max() > -1e-4).all():
                    df[col] = series.clip(lower=0)
                else:
                    mapping_with_negative_energy = df[series < 0]
                    print(df.columns)
                    msg = ""
                    for _, row in mapping_with_negative_energy.iterrows():
                        for k, v in row.items():
                            msg += f"{k}: {v}\n"
                        msg += "\n"
                    raise RuntimeError(f"negative energy:\n{msg}")

    job.stats.n_valid_pmappings = job.stats.n_total_pmappings * prod(
        job.stats.pmapping_keep_rates.values()
    )
    return df, tensor2mapping


def _raise_timeout(signum, frame):
    raise TimeoutError()


def make_tile_shapes(job: "Job"):
    memory_limit = job.options.memory_limit // 8  # Bytes -> bits
    if job.options.memory_limit != float("inf"):
        try:
            resource.setrlimit(resource.RLIMIT_AS, (job.options.memory_limit, job.options.memory_limit))
        except (ValueError, OSError):
            # Ignore permission errors when trying to set memory limits
            pass

    if job.options.time_limit != float("inf"):
        try:
            usage = resource.getrusage(resource.RUSAGE_SELF)
            soft = ceil(usage.ru_utime + usage.ru_stime + job.options.time_limit)
            signal.signal(signal.SIGXCPU, _raise_timeout)
            resource.setrlimit(resource.RLIMIT_CPU, (soft, resource.RLIM_INFINITY))
        except (ValueError, OSError):
            # Ignore permission errors when trying to set CPU limits
            pass

    def format_memory_limit() -> str:
        if memory_limit == float("inf"):
            return "infinite"
        if memory_limit > 1024 * 1024 * 1024:
            return f"{memory_limit / (1024 * 1024 * 1024):.2f} GB"
        elif memory_limit > 1024 * 1024:
            return f"{memory_limit / (1024 * 1024):.2f} MB"
        elif memory_limit > 1024:
            return f"{memory_limit / 1024:.2f} KB"
        else:
            return f"{memory_limit:.2f} B"

    try:
        return _make_tile_shapes(job)
    except MemoryError as e:
        s = f"Job ran out of memory with memory limit {format_memory_limit()}"
        job.stats.log_message(f"Tile shape exploration failed: {s}")
        raise RuntimeError(job.pretty_str()) from e
    except TimeoutError as e:
        s = f"Job timed out with time limit {job.options.time_limit:.2f} seconds"
        job.stats.log_message(f"Tile shape exploration failed: {s}")
        raise RuntimeError(job.pretty_str()) from e

    finally:
        try:
            resource.setrlimit(
                resource.RLIMIT_AS, (resource.RLIM_INFINITY, resource.RLIM_INFINITY)
            )
        except (ValueError, OSError):
            # Ignore permission errors when trying to reset memory limits
            pass
        try:
            resource.setrlimit(
                resource.RLIMIT_CPU, (resource.RLIM_INFINITY, resource.RLIM_INFINITY)
            )
            signal.signal(signal.SIGXCPU, signal.SIG_DFL)
        except (ValueError, OSError):
            # Ignore permission errors when trying to reset CPU limits
            pass
