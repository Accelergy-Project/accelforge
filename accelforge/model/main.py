from collections import defaultdict
from copy import copy, deepcopy
from uuid import uuid4

from accelforge._accelerated_imports import pandas as pd

from accelforge.frontend import arch
from accelforge.frontend.arch import ArchConfigurationName
from accelforge.frontend.arch import Memory
from accelforge.frontend.mapping.mapping import MappingNodeWithChildren
from accelforge.frontend.renames import EinsumName
from accelforge.frontend.spec import Mapping, Spec
from accelforge.util._frozenset import oset
from accelforge.frontend.mapping import (
    Compute,
    Reservation,
    Split,
    Nested,
    NodeList,
    TensorHolder,
    Loop,
)
from accelforge.frontend.workload import Workload
from accelforge.frontend._workload_isl._symbolic import get_rank_variable_bounds
from accelforge.frontend._workload_isl._symbolic import (
    get_stride_and_halo,
    get_rank_variable_relevancy,
)
from accelforge.mapper.FFM._make_pmappings.make_pmappings_from_templates.symbol_relations import (
    get_initial_delta_choices,
)
from accelforge.mapper.FFM._make_pmappings.make_pmapping_templates.make_loops import (
    label_imperfect_tile_shapes,
)
from accelforge.mapper.FFM._pareto_df.df_convention import col_used_in_joining
from accelforge.frontend.mapper.metrics import Metrics


class InvalidMappingError(Exception):
    def __init__(self, *args):
        super().__init__(*args)


def evaluate_mapping(
    spec: Spec,
    flattened_arches: (
        dict[(EinsumName, str, ArchConfigurationName | None), list[arch.Leaf]] | None
    ) = None,
    evaluated_specs: (
        dict[(EinsumName, ArchConfigurationName | None), Spec] | None
    ) = None,
):
    """
    Evaluate a mapping.

    Parameters
    ----------
    spec:
        The specification of architecture, workload, and mapping.
    flattened_arches:
        A dictionary of (EinsumName, compute name, configuration) to lists of
        architecture nodes. These contain the evaluated and flattened architecture for
        that combination of Einsum, compute and arch configuration. If provided, then
        these will be used instead of re-parsing the architecture.
    evaluated_specs:
        A dictionary of (EinsumName, configuration) to evaluated specifications. These
        contain the evaluated specification for that Einsum and arch configuration. If
        provided, then these will be used instead of re-parsing the specification.
    """
    from accelforge.mapper.FFM._join_pmappings.join_pmappings import (
        clean_compress_and_join_pmappings,
    )

    return clean_compress_and_join_pmappings(
        pmappings=_model_pmappings(spec, flattened_arches, evaluated_specs),
        metrics=spec.model.metrics,
        print_progress=False,
        for_model=True,
    )


def _assert_splits_above_reservations(nodes, below_loop: bool = False):
    """
    Assert that, if splits and reservations don't have loops between, the reservations
    are below the splits. This is NOT GENERALLY REQUIRED but the model and mapper will
    assume that the split is below.
    """
    
    failstr = """
    A reservation is above a split. This is not allowed because the model and mapper
    assume that splits are below reservations. Please ensure that all splits are placed
    below any reservations in the mapping, or there is a loop between.
    """
    
    reservation_in_slot = False
    for node in nodes:
        if isinstance(node, Loop):
            below_loop, reservation_in_slot = True, False
        elif isinstance(node, (TensorHolder, Reservation)):
            reservation_in_slot = True
        elif isinstance(node, Split):
            assert not (below_loop and reservation_in_slot), failstr
            for branch in node.nodes:
                _assert_splits_above_reservations(branch.nodes, below_loop)


def _assert_perfect_loops(nodes, rank_variable_shapes):
    """
    Wind-up latency is multiplied by the product of per-loop iteration counts. For
    imperfect, we'd need to track the total iterations of each loop and use that.
    Ctrl-F for WINDUP_LATENCY_PERFECT_ASSUMPTION.
    """
    shapes = dict(rank_variable_shapes)
    for node in nodes:
        if isinstance(node, Loop):
            assert (
                shapes[node.rank_variable] % node.tile_shape == 0
            ), f"Imperfect loop {node} is not supported with wind-up latency"
            shapes[node.rank_variable] = node.tile_shape


def _model_pmappings(
    spec: Spec,
    flattened_arches: (
        dict[(EinsumName, str, ArchConfigurationName | None), list[arch.Leaf]] | None
    ) = None,
    evaluated_specs: (
        dict[(EinsumName, ArchConfigurationName | None), Spec] | None
    ) = None,
):
    """
    Run the model on each pmapping, returning ready-to-join per-Einsum pmappings.
    """
    from accelforge.mapper.FFM._join_pmappings.compatibility import Compatibility
    from accelforge.mapper.FFM._join_pmappings.pmapping_dataframe import (
        PmappingDataframe,
    )
    from accelforge.mapper.FFM._join_pmappings.pmapping_group import PmappingGroup
    from accelforge.mapper.FFM.mappings import MappingResult
    from accelforge.mapper.FFM.pmappings import MultiEinsumPmappings
    from accelforge.mapper.FFM._make_pmappings.make_pmappings import (
        _components_track_latency,
        _shared_components,
        get_rank_variable_bounds_for_all_einsums,
    )
    from accelforge.model.run_model import (
        run_model,
    )
    from accelforge.mapper.FFM._make_pmappings.make_pmapping_templates.make_pmapping_templates import (
        infer_default_binding,
    )
    from accelforge.mapper.FFM._make_pmappings.make_pmappings_from_templates.make_tile_shapes import (
        _calculate_iterations_and_rank_columns,
        _clean_energy_columns,
    )
    from accelforge.mapper.FFM._make_pmappings.pmapper_job import Job

    assert (evaluated_specs is not None) == (
        flattened_arches is not None
    ), f"Provide either flattened_arches or evaluated_specs, not both."

    original_job = Job(
        metrics=spec.model.metrics,
        rank_variable_bounds=get_rank_variable_bounds_for_all_einsums(spec),
        spec_one_einsum=spec,
        resource_usage_tolerance=0,  # spec.model.resource_usage_tolerance,
        objective_tolerance=0,  # spec.model.objective_tolerance,
        workload_n_einsums=len(spec.workload.einsum_names),
        allow_imperfect_all=True,
    )

    einsum2pmappings = {}
    pmapping_objects = {}
    einsum2jobs = {}
    s = (
        "Spec must not be evaluated before evaluating a mapping. Was "
        "this spec returned by spec.calculate_component_costs()?"
    )

    # needs_reservations = not bool(spec.mapping.get_nodes_of_type(Reservation))

    fusable_tensors = spec.workload.shared_tensor_names()
    stride_and_halo = get_stride_and_halo(spec.workload)

    assert not getattr(spec, "_evaluated", False), s
    _assert_splits_above_reservations(spec.mapping.nodes)
    for pmapping in _split_mapping_to_pmappings(spec.mapping, spec.workload):
        _assert_valid_pmapping(pmapping, spec.workload)

        einsum_name = pmapping.nodes[-1].einsum
        compute_name = pmapping.nodes[-1].component
        configuration = pmapping.nodes[-1].arch_configuration
        pmapping_id = uuid4()
        job = copy(original_job)

        if flattened_arches is not None:
            # Cast so that the MappingResult checkers raise good erors when keys aren't
            # in flattened_arches or evaluated_specs.
            mapping_result = MappingResult(spec, flattened_arches, evaluated_specs)
            flattened_arch = mapping_result.get_flattened_arch(
                einsum_name, compute_name, configuration
            )
            cur_spec = mapping_result.get_evaluated_spec(einsum_name, configuration)

        else:
            cur_spec = spec.calculate_component_costs(
                einsum_name=einsum_name,
                area=False,
                configuration=configuration,
            )
            flattened_arch = cur_spec._get_flattened_architecture(
                compute_node=pmapping.nodes[-1].component
            )

        job.spec_one_einsum = cur_spec
        job.einsum_name = pmapping.nodes[-1].einsum
        job.stride_and_halo = stride_and_halo
        # spec, not cur_spec, becuase cur_spec only has one einsum and the delta choices
        # depend on >1 Einsums
        job.initial_delta_choices = get_initial_delta_choices(
            job.einsum_name, spec.workload, stride_and_halo
        )
        pmapping._split_reservations()
        pmapping._split_loop_with_multiple_rank_variables(job.einsum_name)
        pmapping._split_tensor_holders_with_multiple_tensors()
        _add_backing_to_tensor_holders(pmapping)

        job.mapping = pmapping
        job.tensor_to_relevancy = {
            tensor: get_rank_variable_relevancy(
                job.spec_one_einsum.workload.einsums[job.einsum_name], tensor
            )
            for tensor in job.spec_one_einsum.workload.einsums[
                job.einsum_name
            ].tensor_names
        }
        pmapping._clear_irrelevant_reservations(oset(job.tensor_to_relevancy))
        pmapping._clear_reservations()
        pmapping._clear_bindings()

        # component_objects are can become stale from mapper to here
        # if calling just model, they are unset
        pmapping._update_component_objects(cur_spec)

        label_imperfect_tile_shapes(
            pmapping.nodes,
            job.spec_one_einsum.workload.einsums[job.einsum_name],
            job,
        )
        if spec.model._include_wind_up_latency:
            _assert_perfect_loops(pmapping.nodes, job.rank_variable_bounds)

        einsum2jobs[job.einsum_name] = job

        job.flattened_arch = flattened_arch
        shared = (
            oset(m.name for m in flattened_arch)
            if Metrics.RESOURCE_USAGE in spec.mapper.metrics
            else _shared_components(
                spec, flattened_arch, pmapping.nodes, fusable_tensors
            )
        )
        job.memories_track_all = [
            m.name for m in flattened_arch if isinstance(m, Memory) and m.name in shared
        ]
        job.components_track_latency = _components_track_latency(spec, flattened_arch)
        job.ignored_resources = oset()

        job.fusable_tensors = fusable_tensors & oset(job.tensor_to_relevancy)
        einsum = cur_spec.workload.einsums[job.einsum_name]

        infer_default_binding(job.mapping, job)

        _, df, _, _, tensor2mapping, _ = run_model(job, add_reservations=True)

        # Calculate iteration counts and rank columns
        _clean_energy_columns(df, job.metrics)
        _calculate_iterations_and_rank_columns(
            job.mapping.nodes, job, df, job.rank_variable_bounds
        )
        compatibility = Compatibility.from_mapping(
            job.mapping,
            job.fusable_tensors,
            einsum,
        )
        symbol_renames, compatibility = compatibility.make_fused_loop_symbols(
            einsum_name
        )
        for k, v in symbol_renames.items():
            df[v] = df.pop(k)

        new_df = {}
        for key, value in df.items():
            if not col_used_in_joining(key):
                key = f"{job.einsum_name}<SEP>{key}"
            # Want usage both for joining & for per-einsum info
            if key.startswith("usage<SEP>"):
                new_df[f"{job.einsum_name}<SEP>{key}"] = value
            new_df[key] = value
        df = new_df
        df[f"{job.einsum_name}<SEP>mapping"] = pmapping_id

        einsum2pmappings[job.einsum_name] = [
            PmappingGroup(
                compatibility,
                PmappingDataframe(
                    data=pd.DataFrame(df, columns=df.keys(), index=[0]),
                    n_total_pmappings=1,
                    n_valid_pmappings=1,
                    ignored_resources=oset(),
                    drop_valid_reservations=False,
                ),
            )
        ]
        pmapping_objects[job.einsum_name] = {pmapping_id: job.mapping}

    # Restore the original order
    einsum2pmappings = {
        einsum_name: einsum2pmappings[einsum_name]
        for einsum_name in spec.workload.einsum_names
        if einsum_name in einsum2pmappings
    }

    return MultiEinsumPmappings(
        spec=spec,
        einsum2pmappings=einsum2pmappings,
        pmapping_objects=pmapping_objects,
        einsum2jobs=einsum2jobs,
        can_combine_multiple_runs=False,
        einsums_with_pmappings_generated=oset(spec.workload.einsum_names),
        flattened_arches=flattened_arches,
        evaluated_specs=evaluated_specs,
    )


def _add_backing_to_tensor_holders(pmapping: Mapping):
    seen_tensors = oset()
    for node in pmapping.nodes:
        if isinstance(node, TensorHolder):
            new_tensors = oset(node.tensors) - seen_tensors
            node._backing = new_tensors
            seen_tensors.update(new_tensors)


def _split_mapping_worker(node: MappingNodeWithChildren):
    if isinstance(node, Split):
        for subnodes in node.nodes:
            yield from _split_mapping_worker(subnodes)
        return

    assert isinstance(node, Nested), "BUG"

    for n in node.nodes[:-1]:
        assert not isinstance(n, MappingNodeWithChildren), "BUG"

    if not isinstance(node.nodes[-1], MappingNodeWithChildren):
        yield node.nodes
        return

    for subnodes in _split_mapping_worker(node.nodes[-1]):
        yield node.nodes[:-1] + subnodes


def _split_mapping_to_pmappings(mapping: Mapping, workload: Workload):
    """
    A DFS-like algorithm to split a mapping into pmappings at Split nodes.

    DFS has to be modified because the tree has list of nodes for nested nodes
    instead of links to children.
    """
    for nodes in _split_mapping_worker(mapping):
        pmapping = Mapping(nodes=deepcopy(nodes))
        pre_merged = mapping._pre_merged_pmappings.get(pmapping.nodes[-1].einsum)
        if pre_merged is not None:
            _drop_duplicated_nodes(pmapping, pre_merged)
        _remove_storage_of_unrelevant_tensors(pmapping, workload)
        yield pmapping


def _drop_duplicated_nodes(pmapping: Mapping, pre_merged: Nested):
    """
    If merging added additional nodes to this pmapping from other pmappings, drop them
    """
    my_nodes, depth = defaultdict(set), 0
    for node in pre_merged.nodes:
        if isinstance(node, Loop):
            depth += 1
        elif isinstance(node, TensorHolder):
            for tensor in node.tensors:
                my_nodes[node.component, tensor].add(depth)
        elif isinstance(node, Reservation):
            for purpose in node.purposes:
                my_nodes[node.resource, purpose].add(depth)

    new_nodes, depth = [], 0
    for node in pmapping.nodes:
        if isinstance(node, Loop):
            depth += 1
        elif isinstance(node, TensorHolder):
            node.tensors = [
                t
                for t in node.tensors
                if depth in my_nodes.get((node.component, t), ())
            ]
            if not node.tensors:
                continue
        elif isinstance(node, Reservation):
            node.purposes = [
                p
                for p in node.purposes
                if (node.resource, p) not in my_nodes
                or depth in my_nodes[node.resource, p]
            ]
            if not node.purposes:
                continue
        new_nodes.append(node)
    pmapping.nodes = new_nodes


def _remove_storage_of_unrelevant_tensors(pmapping: Mapping, workload: Workload):
    """
    Remove tensors from Storage nodes that are not relevant to the Einsum being
    mapped.
    """
    einsum_name = pmapping.nodes[-1].einsum
    einsum = workload.einsums[einsum_name]
    relevant_tensors = oset(t.name for t in einsum.tensor_accesses)

    new_nodes = []
    for node in pmapping.nodes:
        if isinstance(node, TensorHolder):
            node.tensors = [t for t in node.tensors if t in relevant_tensors]
            if node.tensors:
                new_nodes.append(node)
        else:
            new_nodes.append(node)

    pmapping.nodes = new_nodes


def _assert_valid_pmapping(pmapping: Mapping, workload: Workload):
    """Assert that pmapping has loops with shape 1."""
    einsum_name = pmapping.nodes[-1].einsum
    rank_variables = {
        rv
        for rv, bound in get_rank_variable_bounds(workload, einsum_name).items()
        if bound > 1
    }
    for node in pmapping.nodes:
        if isinstance(node, Loop) and node.tile_shape == 1:
            if isinstance(node.rank_variable, set):
                rank_variables.difference_update(node.rank_variable)
            else:
                rank_variables.discard(node.rank_variable)
    if len(rank_variables) > 0:
        raise InvalidMappingError(
            f"Missing loop with shape 1 for rank variables {rank_variables} in Einsum {einsum_name}"
        )
