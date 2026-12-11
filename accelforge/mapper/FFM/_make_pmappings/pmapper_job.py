from dataclasses import dataclass, field, replace
import logging
from uuid import UUID, uuid4

from accelforge.frontend.arch._flattened_arch import FlattenedArch
from accelforge.util._frozenset import oset
from accelforge.frontend.mapping import (
    Mapping,
)
from accelforge.frontend.spec import Spec
from accelforge.frontend._workload_isl._symbolic import (
    Relevant,
    PartiallyRelevant,
    get_rank_variable_relevancy,
    get_stride_and_halo,
)
from accelforge.frontend.workload import (
    Einsum,
    EinsumName,
    RankVariable,
    TensorName,
    Workload,
    Rank,
)

from accelforge.frontend.mapper import Metrics
from accelforge.mapper.FFM._join_pmappings.compatibility import (
    Compatibility,
)
from accelforge.mapper.FFM._make_pmappings.contraints.constraints import (
    MappingConstraints,
    _ConstraintLambda,
)
from accelforge.util.parallel import _expfmt
from accelforge.util._itertools import first
from accelforge.frontend.mapping import Reservation as ReservationNode

StrideAndHalo = dict[
    tuple[EinsumName, TensorName],
    dict[tuple[Rank, RankVariable], tuple[int, int]],
]


@dataclass(frozen=True, eq=False)
class EinsumContext:
    """The Einsum and architecture. Shared by every job made from it."""

    spec_one_einsum: Spec
    """ Spec evaluated for this Einsum (and arch configuration) only. """
    einsum_name: EinsumName
    flattened_arch: FlattenedArch
    rank_variable_bounds: dict[RankVariable, int]
    workload_n_einsums: int
    """ Number of Einsums in the full workload. """
    stride_and_halo: StrideAndHalo
    initial_delta_choices: dict[RankVariable, frozenset[int]]
    tensor_to_relevancy: dict[
        TensorName, dict[RankVariable, Relevant | PartiallyRelevant]
    ]
    """ Tensor --> dict of rank variables: relevancy"""
    fusable_tensors: set[TensorName]
    """ Tensors of this Einsum that are shared with other Einsums. """
    intermediate_tensors: set[TensorName]
    """ Tensors of this Einsum that are both produced and consumed in the workload. """

    @property
    def einsum(self) -> Einsum:
        return self.spec_one_einsum.workload.einsums[self.einsum_name]

    @property
    def is_copy_operation(self) -> bool:
        return self.einsum.is_copy_operation

    @classmethod
    def build(
        cls,
        spec_one_einsum: Spec,
        full_workload: Workload,
        einsum_name: EinsumName,
        flattened_arch: FlattenedArch,
        rank_variable_bounds: dict[RankVariable, int],
        stride_and_halo: StrideAndHalo | None = None,
        initial_delta_choices: dict[RankVariable, frozenset[int]] | None = None,
    ) -> "EinsumContext":
        """
        Derive the per-Einsum context. `full_workload` is needed because
        `spec_one_einsum` holds only one Einsum, while stride/halo, delta choices and
        fusable/intermediate tensors depend on the others. Pass `stride_and_halo` and
        `initial_delta_choices` if they were already computed for the workload.
        """
        from accelforge.mapper.FFM._make_pmappings.make_pmappings_from_templates.symbol_relations import (
            get_initial_delta_choices,
        )

        if stride_and_halo is None:
            stride_and_halo = get_stride_and_halo(full_workload)
        if initial_delta_choices is None:
            initial_delta_choices = get_initial_delta_choices(
                einsum_name, full_workload, stride_and_halo
            )

        einsum = spec_one_einsum.workload.einsums[einsum_name]
        einsum_tensors = einsum.tensor_names
        all_einsums = full_workload.einsums
        input_tensors = oset.union(*[e.input_tensor_names for e in all_einsums])
        output_tensors = oset.union(*[e.output_tensor_names for e in all_einsums])

        return cls(
            spec_one_einsum=spec_one_einsum,
            einsum_name=einsum_name,
            flattened_arch=flattened_arch,
            rank_variable_bounds=rank_variable_bounds,
            workload_n_einsums=len(full_workload.einsum_names),
            stride_and_halo=stride_and_halo,
            initial_delta_choices=initial_delta_choices,
            tensor_to_relevancy={
                tensor: get_rank_variable_relevancy(einsum, tensor)
                for tensor in einsum_tensors
            },
            fusable_tensors=full_workload.shared_tensor_names() & einsum_tensors,
            intermediate_tensors=input_tensors & output_tensors & einsum_tensors,
        )


@dataclass(frozen=True, eq=False)
class SearchOptions:
    metrics: Metrics
    objective_tolerance: float
    resource_usage_tolerance: float
    explore_imperfect_spatial_loops: bool
    explore_imperfect_temporal_loops: bool
    time_limit: float | int = float("inf")
    memory_limit: float | int = float("inf")

    @classmethod
    def for_mapper(cls, spec: Spec, metrics: Metrics) -> "SearchOptions":
        return cls(
            metrics=metrics,
            objective_tolerance=spec.mapper.objective_tolerance,
            resource_usage_tolerance=spec.mapper.resource_usage_tolerance,
            explore_imperfect_spatial_loops=bool(
                spec.mapper.explore_imperfect_spatial_loops
            ),
            explore_imperfect_temporal_loops=bool(
                spec.mapper.explore_imperfect_temporal_loops
            ),
        )

    @classmethod
    def for_model(cls, spec: Spec) -> "SearchOptions":
        """Evaluate a given mapping exactly: no tolerance, any loop shape allowed."""
        return cls(
            metrics=spec.model.metrics,
            objective_tolerance=0,
            resource_usage_tolerance=0,
            explore_imperfect_spatial_loops=True,
            explore_imperfect_temporal_loops=True,
        )


@dataclass(frozen=True, eq=False)
class TrackingConfig:
    """Which resources and components to track for a job."""

    memories_track_all: list[str]
    """ Memories to track for reservations that may be shared accross pmappings."""
    memories_track_pmappings_only: list[str]
    """ Memories to track for reservations that are never shared accross pmappings."""
    ignored_resources: set[str]
    components_track_latency: set[str]
    """ Components whose latency may be shared across pmappings """


@dataclass(eq=False)
class JobStats:
    """Counters and messages collected while a job is explored."""

    n_total_pmappings: int = 1
    n_valid_pmappings: int = 1
    n_evaluated_pmappings: int = 0
    pmapping_keep_rates: dict[str, float] = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)

    def log_porp_pmappings_kept(
        self,
        cause: str,
        porp_kept: float,
        out_of: int = None,
    ):
        if out_of is not None:
            n_kept = porp_kept * out_of + (self.n_total_pmappings - out_of)
            porp_kept = n_kept / self.n_total_pmappings

        if any(x == 0 for x in self.pmapping_keep_rates.values()):
            return

        self.pmapping_keep_rates.setdefault(cause, 1)
        self.pmapping_keep_rates[cause] *= porp_kept

    def log_message(self, message: str):
        self.messages.append(message)
        logging.info(message)

    def copy(self) -> "JobStats":
        return replace(
            self,
            pmapping_keep_rates=self.pmapping_keep_rates.copy(),
            messages=self.messages.copy(),
        )

    def pretty_str(self) -> str:
        s = f"Messages:\n"
        for m in self.messages:
            s += f"\t{m}\n"
        s += f"Total pmappings: {self.n_total_pmappings}\n"
        s += f"Valid pmappings: {self.n_valid_pmappings}\n"
        s += f"One in {_expfmt(self.n_total_pmappings / self.n_valid_pmappings)} pmappings is valid\n"
        s += f"Number of pmappings evaluated: {self.n_evaluated_pmappings}\n"
        s += f"One in {_expfmt(self.n_evaluated_pmappings / self.n_total_pmappings)} pmappings was evaluated\n"
        s += f"Pmapping elimination reasons:\n"
        for cause, keep_rate in self.pmapping_keep_rates.items():
            s += f"\t{cause} kept one in {_expfmt(1/keep_rate)} pmappings\n"
        return s


@dataclass
class Job:
    ctx: EinsumContext
    options: SearchOptions

    tracking: TrackingConfig | None = None
    """ Set once all pmapping templates exist (see `get_components_to_track`). """

    job_id: UUID = field(default_factory=uuid4)
    mapping: Mapping | None = None
    constraints: MappingConstraints | None = None
    compatibility: Compatibility | None = None
    ranks_with_tile_pattern: set[Rank] | None = None

    stats: JobStats = field(default_factory=JobStats)

    def for_template(self, mapping: Mapping, constraints: MappingConstraints) -> "Job":
        """A new job, with new ID and copied stats, for one pmapping template."""
        return replace(
            self,
            job_id=uuid4(),
            mapping=mapping,
            constraints=constraints,
            compatibility=None,
            stats=self.stats.copy(),
        )

    def pretty_str(self) -> str:
        constraints = self.constraints.get_all_constraints()
        node2constraints: dict[int, list[_ConstraintLambda]] = {}
        for constraint in constraints:
            for target_index in constraint._target_node_indices:
                l = node2constraints.setdefault(target_index, [])
                l.append(constraint)

        # Reservations are added after mapping generation so it messes up the indexing
        mapping = [n for n in self.mapping.nodes if not isinstance(n, ReservationNode)]

        s = ""
        s += "=" * 80 + "\n"
        s += f"Mapper job with ID {self.job_id}\n"
        s += f"Einsum name: {self.ctx.einsum_name}\n"
        s += f"Rank variable bounds: {self.ctx.rank_variable_bounds}\n"
        s += f"Compute node name: {self.ctx.flattened_arch[-1].name}\n"
        s += f"Mapping:\n"
        for i, node in enumerate(mapping):
            cur_constraints = sorted(
                constraints.index(c) for c in node2constraints.get(i, [])
            )
            s += f"\t{i} {node.compact_str()} constrained by {cur_constraints}\n"
        s += self.constraints.pretty_str()
        s += self.stats.pretty_str()
        s += "=" * 80 + "\n"
        return s

    def __copy__(self) -> "Job":
        return replace(self, stats=self.stats.copy())


class SameSpecJobs(list[Job]):
    @property
    def spec_one_einsum(self) -> Spec:
        return first(self).ctx.spec_one_einsum

    @property
    def rank_variable_bounds(self) -> dict[RankVariable, int]:
        return first(self).ctx.rank_variable_bounds

    @property
    def metrics(self) -> Metrics:
        return first(self).options.metrics


class SameEinsumJobs(SameSpecJobs):
    def check_invariance(self):
        all_einsums = oset(job.ctx.einsum_name for job in self)
        if len(all_einsums) > 1:
            raise RuntimeError("broken invariance: not all Einsums are equal.")

    @property
    def fusable_tensors(self) -> set[TensorName]:
        return first(self).ctx.fusable_tensors

    @property
    def einsum_name(self) -> set[EinsumName]:
        return first(self).ctx.einsum_name

    @property
    def stride_and_halo(self) -> StrideAndHalo:
        return first(self).ctx.stride_and_halo

    @property
    def is_copy_op(self) -> bool:
        return first(self).ctx.is_copy_operation


class SameCompatibilityJobs(SameEinsumJobs):
    """Jobs with the same compatibility before tile shape exploration."""

    def check_invariance(self):
        all_compatibilities = oset(job.compatibility for job in self)
        if len(all_compatibilities) > 1:
            raise RuntimeError(
                "broken invariance: " "not all compatibilities are equal."
            )

    @property
    def compatibility(self) -> Compatibility:
        return first(self).compatibility

    def split(self) -> list["SameCompatibilityJobs"]:
        return [SameCompatibilityJobs([j]) for j in self]


class SameTemplateJobs(SameCompatibilityJobs):
    """Jobs with the same template."""

    @property
    def mapping(self) -> Mapping:
        return self.mapping
