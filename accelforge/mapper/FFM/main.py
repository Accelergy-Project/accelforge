from copy import deepcopy
import inspect
import os
from typing import Callable
import joblib
import logging

from accelforge import arch
from accelforge import Spec
from accelforge.frontend.mapper.metrics import Metrics
from accelforge.mapper.FFM.pmappings import MultiEinsumPmappings
from accelforge.mapper.FFM.mappings import Mappings
import accelforge.mapper.FFM._make_pmappings.make_pmappings as pmapper
from accelforge.frontend.workload import EinsumName
from accelforge.mapper.FFM._join_pmappings.join_pmappings import (
    JoinRunParameters,
    JoinStatistics,
    clean_compress_and_join_pmappings,
)
from accelforge.mapper.FFM._pareto_df.df_convention import col_used_in_pareto
from accelforge._accelerated_imports import pd

from accelforge.util import delayed, _fillna_and__numeric_cast, parallel, oset

logger = logging.getLogger(__name__)


def _closest_row(evaluated: pd.DataFrame, mapper_row: pd.Series) -> int:
    """The evaluated row whose objectives and reservations match the mapper's."""
    error = pd.Series(0.0, index=evaluated.index)
    for c in evaluated.columns:
        if not col_used_in_pareto(c) or c == "Total<SEP>mapping" or c not in mapper_row:
            continue
        expected = mapper_row[c]
        error += abs(evaluated[c] - expected) / max(abs(expected), 1)
    return int(error.argmin())


def map_workload_to_arch(
    spec: Spec,
    einsum_names: list[EinsumName] | None = None,
    can_combine_multiple_runs: bool = False,
    cache_dir: str | None = None,
    one_pbar_only: bool = False,
    print_progress: bool = True,
    print_number_of_pmappings: bool = False,
    eval_in_detail: bool = True,
    _pmapping_row_filter_function: Callable[[pd.Series], bool] | None = None,
    report_statistics: bool = False,
) -> Mappings | tuple[Mappings, dict[JoinRunParameters, JoinStatistics]]:
    """
    Maps a workload to an architecture using the AccelForge Fast and Fusiest Mapper
    (FFM).

    Parameters
    ----------
    spec:
        The Spec to map.
    einsum_names:
        The einsum names to map. If None, all einsums will be mapped.
    can_combine_multiple_runs:
        If True, allows combining multiple make_pmappings runs (e.g. ``pmappings =
        make_pmappings(*args_a) | make_pmappings(*args_b)``). Set to False for faster
        execution.
    cache_dir:
        The directory to cache pmappings in. If None, no caching will be done.
    one_pbar_only:
        Whether to only print only a single progress bar. If this is True, then only a
        progress bar will be created for making tile shapes, which is generally the
        longest-running part of the mapping process.
    print_progress:
        Whether to print progress of the mapping process, including progress bars.
    print_number_of_pmappings:
        Whether to print the number of pmappings for each einsum.
    eval_in_detail:
        Whether to run model for each resulting mapping to get more details.
    _pmapping_row_filter_function:
        A function that takes in a row of the pmapping dataframe and returns True if the
        row should be included in the final mappings, and False otherwise. If None, all
        rows will be included.
    report_statistics:
        If True, also return statistics about joining. See `join_pmappings`.

    Returns
    -------
    Mappings | tuple[Mappings, dict[JoinRunParameters, JoinStatistics]]
        The mappings, and the joining statistics if ``report_statistics`` is True.
    """
    from accelforge.model.main import evaluate_mapping

    if one_pbar_only:
        print_progress = False
        print_number_of_pmappings = False

    pmappings = make_pmappings(
        spec,
        einsum_names=einsum_names,
        print_progress=print_progress,
        can_combine_multiple_runs=can_combine_multiple_runs,
        cache_dir=cache_dir,
        print_number_of_pmappings=print_number_of_pmappings,
        one_pbar_only=one_pbar_only,
    )

    mappings = join_pmappings(
        pmappings,
        require_all_einsums=False,
        _pmapping_row_filter_function=_pmapping_row_filter_function,
        print_progress=print_progress,
        metrics=spec.mapper.metrics,
        report_statistics=report_statistics,
    )
    if report_statistics:
        mappings, statistics = mappings

    if not eval_in_detail:
        return (mappings, statistics) if report_statistics else mappings

    def eval_mapping(i, spec, mappings):
        local_spec = deepcopy(spec)
        local_spec.model.metrics = local_spec.mapper.info_metrics
        local_spec.mapping = mappings.data.iloc[i]["Total<SEP>mapping"](
            _for_model=True,
        )
        try:
            this_mapping = evaluate_mapping(
                local_spec,
                flattened_arches=mappings._flattened_arches,
                evaluated_specs=mappings._evaluated_specs,
            )
            # Parallel exploration re-evaluates every sequential/parallel combination of
            # the mapping, so keep the one that matches the mapper's objectives.
            if len(this_mapping.data) > 1:
                row = _closest_row(this_mapping.data, mappings.data.iloc[i])
                this_mapping.data = this_mapping.data.iloc[[row]]
        except:
            # import os

            # os.makedirs(f"error_{i}", exist_ok=True)
            # for c in mappings.data.columns:
            #     if "mapping" in c and c != "Total<SEP>mapping":
            #         svg = mappings.data.iloc[i][c].render()
            #         with open(
            #             f"error_{i}/{c}_{mappings.data.iloc[i][c]._template_index}.svg",
            #             "w",
            #         ) as f:
            #             f.write(svg)
            # with open(f"error_{i}/mapping.svg", "w") as f:
            #     f.write(mappings.data.iloc[i]["Total<SEP>mapping"].render())
            # import accelforge
            # import os
            # # add to the environment variable
            # os.environ["NO_JOIN_MAPPING_VISUALIZATION"] = "True"
            # mapping = mappings.data.iloc[i]["Total<SEP>mapping"]()
            # accelforge.frontend.mapping._NO_JOIN_MAPPING_VISUALIZATION = True
            # with open(f"error_{i}/mapping_unzipped.svg", "w") as f:
            #     f.write(mapping.render())
            raise
        return i, this_mapping.data

    results = [None] * len(mappings.data)
    use_pbar = (print_progress or one_pbar_only) and len(mappings.data) > 1
    for i, result in parallel(
        [delayed(eval_mapping)(i, spec, mappings) for i in range(len(mappings.data))],
        pbar="Evaluating chosen mappings in detail" if use_pbar else None,
        return_as="generator_unordered",
    ):
        results[i] = result

    # for i, r in enumerate(results):
    #     print(f'Result {i}')
    #     for c in r.columns:
    #         if "Total" in c or "reservation" in c:
    #             print(f'\t{c}: {r[c]}')

    mappings.data = _fillna_and__numeric_cast(pd.concat(results), 0)
    if report_statistics:
        return mappings, statistics
    return mappings


def make_pmappings(
    spec: Spec,
    einsum_names: list[EinsumName] | None = None,
    can_combine_multiple_runs: bool = False,
    cache_dir: str | None = None,
    print_progress: bool = True,
    print_number_of_pmappings: bool = False,
    one_pbar_only: bool = False,
) -> MultiEinsumPmappings:
    """
    Creates pmappings for a spec. Pmappings must be joined together using
    `join_pmappings` to create a full mapping.

    Parameters
    ----------
    spec:
        The Spec to generate pmappings for.
    einsum_names:
        The einsum names to generate pmappings for. If None, all einsums will be
        included.
    can_combine_multiple_runs:
        If True, allows combining multiple make_pmappings runs (e.g. ``pmappings =
        make_pmappings(*args_a) | make_pmappings(*args_b)``). Set to False for faster
        execution.
    cache_dir:
        The directory to cache pmappings in. If None, no caching will be done.
    one_pbar_only:
        Whether to only print only a single progress bar. If this is True, then only a
        progress bar will be created for making tile shapes, which is generally the
        longest-running part of the mapping process.
    print_progress:
        Whether to print progress of the mapping process, including progress bars.
    print_number_of_pmappings:
        Whether to print the number of pmappings for each einsum.

    Returns:
        A MultiEinsumPmappings object.
    """
    kwargs = dict(
        spec=spec,
        einsum_names=einsum_names,
        can_combine_multiple_runs=can_combine_multiple_runs,
        print_progress=print_progress,
        one_pbar_only=one_pbar_only,
    )
    assert len(kwargs) == len(inspect.signature(_make_pmappings).parameters)

    if cache_dir is None:
        result = _make_pmappings(**kwargs)
    else:

        @joblib.Memory(location=os.path.join(cache_dir), compress=True).cache
        def _make_pmappings_cached(**kwargs) -> MultiEinsumPmappings:
            return _make_pmappings(**kwargs)

        result = _make_pmappings_cached(**kwargs)

    if print_number_of_pmappings:
        print(result.n_pmapping_string())

    return result


def join_pmappings(
    pmappings: MultiEinsumPmappings,
    metrics: Metrics,
    require_all_einsums: bool = True,
    _pmapping_row_filter_function: Callable[[pd.Series], bool] | None = None,
    print_progress: bool = True,
    _skip_invalid: bool = True,
    _combine_reservations: bool = True,
    _runtime_log_file: str | None = None,
    report_statistics: bool = False,
) -> Mappings | tuple[Mappings, dict[JoinRunParameters, JoinStatistics]]:
    """
    Joins pmappings into a full mappings for the entire workload. Pmappings can be
    generated using `make_pmappings`.

    Parameters
    ----------
    pmappings:
        The pmappings to join.
    require_all_einsums:
        If True, all einsums in the workload must have pmappings. If False, only einsums
        that have pmappings will be included in the final mappings.
    _pmapping_row_filter_function:
        A function that takes in a row of the pmapping dataframe and returns True if the
        row should be included in the final mappings, and False otherwise. If None, all
        rows will be included.
    print_progress:
        Whether to print progress of the mapping process, including progress bars.
    metrics:
        The metrics to optimize when joining pmappings.
    _skip_invalid:
        If True, skip joining incompatible pmappings. If False, join all pairs.
    _combine_reservations:
        If True, consolidate reservations to increase pruning effectiveness.
    _runtime_log_file:
        If set, append per-step runtime as JSON lines to this file.
    report_statistics:
        If True, also return statistics about joining. Joining may be run several
        times with different pruning tolerances, so the statistics are a dictionary
        mapping a `JoinRunParameters` for each run to that run's `JoinStatistics`.
    Returns
    -------
    Mappings | tuple[Mappings, dict[JoinRunParameters, JoinStatistics]]
        A Mappings object containing all valid, optimal mappings for the workload, and
        the joining statistics if ``report_statistics`` is True.
    """
    spec = pmappings.spec
    if _skip_invalid is not True:
        spec.mapper._skip_invalid = _skip_invalid
    if _combine_reservations is not True:
        spec.mapper._combine_reservations = _combine_reservations
    if _runtime_log_file is not None:
        spec.mapper._runtime_log_file = _runtime_log_file
    return clean_compress_and_join_pmappings(
        pmappings=pmappings,
        metrics=metrics,
        require_all_einsums=require_all_einsums,
        _pmapping_row_filter_function=_pmapping_row_filter_function,
        print_progress=print_progress,
        for_model=False,
        report_statistics=report_statistics,
    )


def _make_pmappings(
    spec: Spec,
    einsum_names: list[EinsumName] | None = None,
    can_combine_multiple_runs: bool = False,
    print_progress: bool = True,
    one_pbar_only: bool = False,
) -> MultiEinsumPmappings:
    if einsum_names is None:
        einsum_names = [e.name for e in spec.workload.einsums]

    pmapping_groups, pmapping_objects, einsum2jobs = pmapper.make_pmappings(
        spec,
        metrics=spec.mapper.metrics,
        einsum_names=einsum_names,
        can_combine_multiple_runs=can_combine_multiple_runs,
        print_progress=print_progress,
        one_pbar_only=one_pbar_only,
    )

    flattened_arches = {}
    evaluated_specs = {}
    for einsum_name, jobs in einsum2jobs.items():
        for job in jobs:
            compute_name = job.flattened_arch[-1].name
            configuration = job.mapping.nodes[-1].arch_configuration
            key = (einsum_name, compute_name, configuration)
            flattened_arches[key] = job.flattened_arch
            evaluated_specs[(einsum_name, configuration)] = job.spec_one_einsum

    m = MultiEinsumPmappings(
        spec,
        pmapping_groups,
        pmapping_objects,
        einsum2jobs,
        can_combine_multiple_runs=can_combine_multiple_runs,
        einsums_with_pmappings_generated=oset(
            einsum_names if einsum_names else spec.workload.einsum_names
        ),
        flattened_arches=flattened_arches,
        evaluated_specs=evaluated_specs,
    )

    return m
