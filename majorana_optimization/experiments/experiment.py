from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .job import Job


class Experiment(ABC):
    """One experiment of the paper: a config section expanded into jobs, and the code that runs one job."""

    NAME: str = ""

    LINALG_EXTRA_RESTARTS: int = 3

    DEFAULT_N_ROUND_HYPERPLANES: int = 256

    DEFAULT_N_SHOTS: int = 512

    @staticmethod
    def _gw_sweep_limit(params: Dict[str, Any]) -> Dict[str, int]:
        """The sweep limit of the SDP of GW, when the config states one.

        :param params: the job parameters, or a method entry of the config.
        :return: ``{"max_sweeps": limit}`` when one is stated, else no keyword at all.
        :rtype: Dict[str, int]
        """
        if "max_sweeps" not in params:
            return {}
        limit = params["max_sweeps"]
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(
                f"max_sweeps must be a positive integer written as one (5000, not 5000.0 or 1e4), got {limit!r}; "
                "leave the key out for the solver's default"
            )
        return {"max_sweeps": limit}

    @staticmethod
    def graph_is_valid(name: str, n_nodes: int, params: Dict[str, Any]) -> bool:
        """Whether a ``GRAPH_REGISTRY`` graph family exists at the given size .

        :param name: the graph-family name (a ``GRAPH_REGISTRY`` key).
        :param n_nodes: the number of nodes.
        :param params: the extra constructor parameters of the graph family.
        :return: ``True`` when the ``(name, n_nodes, params)`` combination is constructible.
        :rtype: bool
        """
        if name == "chordal_cycle":
            from ..graphs import ChordalCycleGraphInstance

            n_chords = int(params.get("n_chords", 0))
            return n_nodes >= ChordalCycleGraphInstance.MIN_NODES and (
                0 <= n_chords <= ChordalCycleGraphInstance.max_chords(n_nodes)
            )
        if name == "sparse":
            degree = int(params.get("degree", 3))
            return n_nodes > degree and (n_nodes * degree) % 2 == 0
        return True

    @staticmethod
    def graph_list(spec: List[Union[str, Dict[str, Any]]]) -> List[Tuple[str, Dict[str, Any]]]:
        """Normalize a config ``graphs`` list into explicit ``(name, params)`` pairs.

        :param spec: a list whose entries are either plain graph-family names or ``{"name": ..., "params": {...}}``
            mappings.
        :return: one ``(name, params)`` pair per entry, in config order.
        :rtype: List[Tuple[str, Dict[str, Any]]]
        """
        entries: List[Tuple[str, Dict[str, Any]]] = []
        for entry in spec:
            if isinstance(entry, dict):
                entries.append((str(entry["name"]), dict(entry.get("params", {}))))
            else:
                entries.append((str(entry), {}))
        return entries

    @staticmethod
    def seed_list(spec: Union[List[int], Dict[str, int]]) -> List[int]:
        """Expand a seed specification into an explicit list.

        :param spec: either an explicit list of seeds or ``{"start": a, "stop": b}`` (half-open, like ``range``).
        :return: the seeds.
        :rtype: List[int]
        """
        if isinstance(spec, dict):
            return list(range(int(spec["start"]), int(spec["stop"])))
        return [int(seed) for seed in spec]

    @staticmethod
    def edge_list(adjacency: Any) -> List[List[float]]:
        """The weighted upper-triangle edges of a symmetric adjacency, as ``[i, j, w]`` triples.

        :param adjacency: the symmetric, zero-diagonal weighted adjacency matrix.
        :return: one ``[i, j, w]`` triple per edge (``i < j``), in row-major order.
        :rtype: List[List[float]]
        """
        import numpy as np

        matrix = np.asarray(adjacency, dtype=float)
        rows, cols = np.triu_indices(matrix.shape[0], k=1)
        values = matrix[rows, cols]
        mask = np.abs(values) > 1e-12
        return [[int(i), int(j), float(w)] for i, j, w in zip(rows[mask], cols[mask], values[mask])]

    @staticmethod
    def is_out_of_memory(error: BaseException) -> bool:
        """Whether an exception is an allocation failure, whatever type it arrived as.

        :param error: the exception.
        :return: ``True`` for an allocation failure anywhere in its cause/context chain.
        :rtype: bool
        """
        import torch

        markers = ("out of memory", "alloc_failed", "can't allocate memory", "cannot allocate memory")
        seen, pending = set(), [error]
        while pending:
            current = pending.pop()
            if current is None or id(current) in seen:
                continue
            seen.add(id(current))
            if isinstance(current, (torch.OutOfMemoryError, MemoryError)):
                return True
            if isinstance(current, RuntimeError) and any(marker in str(current).lower() for marker in markers):
                return True
            pending.append(current.__cause__)
            if not (current.__suppress_context__ and current.__cause__ is None):
                pending.append(current.__context__)
        return False

    @staticmethod
    def detached_error(error: BaseException) -> BaseException:
        """The exception without its traceback (nor its chained exceptions' tracebacks), to keep for a later re-raise.

        :param error: the exception.
        :return: the same exception object, tracebacks dropped.
        :rtype: BaseException
        """
        import traceback

        if error.__traceback__ is not None:
            error.add_note("".join(traceback.format_exception(error)).rstrip())
        seen, pending = set(), [error]
        while pending:
            current = pending.pop()
            if current is None or id(current) in seen:
                continue
            seen.add(id(current))
            current.__traceback__ = None
            pending.extend([current.__cause__, current.__context__])
        return error

    @classmethod
    def log(cls, message: str) -> None:
        """Print a progress line, prefixed with the experiment name and the current memory use.

        :param message: the progress message.
        """
        import os

        rss_mb = -1
        try:
            with open(f"/proc/{os.getpid()}/statm") as handle:
                rss_mb = int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // (1024 * 1024)
        except (OSError, ValueError, IndexError):
            pass
        print(f"[{cls.NAME} rss={rss_mb}MB] {message}", flush=True)

    @staticmethod
    def float64_job(method):
        """Decorator running a job body under a float64 default dtype, restoring the prior default after.

        :param method: the job method to wrap.
        :return: the wrapped method.
        """
        import functools

        @functools.wraps(method)
        def wrapper(*args, **kwargs):
            import torch

            previous = torch.get_default_dtype()
            torch.set_default_dtype(torch.float64)
            try:
                return method(*args, **kwargs)
            finally:
                torch.set_default_dtype(previous)

        return wrapper

    @classmethod
    def fit_with_restarts(
        cls,
        build_model: Any,
        adjacency: Any,
        n_restarts: int = 3,
    ) -> Any:
        """Fit a variational model, restarting from a jittered initialization when a descent diverges.

        :param build_model: callable ``(attempt: int) -> model``; must honour ``angle_jitter`` at ``attempt > 0`` (the
            experiments pass it to the model constructor).
        :param adjacency: the problem adjacency matrix.
        :param n_restarts: total number of attempts (first one included).
        :return: the first successfully fitted model.
        """
        import numpy as np
        import torch

        last_error: Optional[BaseException] = None
        base_budget = max(1, int(n_restarts))
        budget, attempt = base_budget, 0
        while attempt < budget:
            model = build_model(attempt)
            try:
                model.fit(adjacency)
                with torch.no_grad():
                    energy = float(model())
            except Exception as error:  # noqa: BLE001
                if cls.is_out_of_memory(error):
                    raise
                last_error = cls.detached_error(error)
                if isinstance(error, torch.linalg.LinAlgError):
                    budget = min(budget + 1, base_budget + cls.LINALG_EXTRA_RESTARTS)
                    cls.log(
                        f"fit attempt {attempt} hit a linear-algebra failure ({error}); restarting with stronger "
                        f"jitter (attempt budget now {budget})"
                    )
                else:
                    cls.log(f"fit attempt {attempt} failed ({type(error).__name__}: {error}); restarting jittered")
            else:
                if np.isfinite(energy):
                    if attempt > 0:
                        cls.log(f"fit recovered on attempt {attempt}")
                    return model
                cls.log(f"fit attempt {attempt} landed on a non-finite energy; restarting jittered")
            attempt += 1
        if last_error is not None:
            raise last_error
        raise RuntimeError(f"every fit attempt of {cls.NAME} landed on a non-finite energy")

    @staticmethod
    def rounded_partition_of(model: Any) -> Optional[List[int]]:
        """The 0/1 assignment a model's rounding read-out settled on, when the model kept one.

        :param model: the model whose rounding read-out just ran.
        :return: the partition, or ``None`` when the model records none.
        :rtype: Optional[List[int]]
        """
        partition = getattr(model, "rounded_partition_", None)
        return None if partition is None else [int(bit) for bit in partition]

    @classmethod
    def fit_best_of(
        cls,
        build_model: Any,
        adjacency: Any,
        n_candidates: int = 3,
    ) -> Any:
        """Fit ``n_candidates`` independently initialized models and return the lowest-energy one.

        :param build_model: callable ``(attempt: int) -> model``, as in :meth:`fit_with_restarts`.
        :param adjacency: the problem adjacency matrix.
        :param n_candidates: number of independent fits.
        :return: the fitted model with the lowest finite energy.
        """
        import numpy as np
        import torch

        best_model, best_energy = None, np.inf
        last_error: Optional[BaseException] = None
        for attempt in range(max(1, int(n_candidates))):
            model = build_model(attempt)
            try:
                model.fit(adjacency)
                with torch.no_grad():
                    energy = float(model())
            except Exception as error:  # noqa: BLE001
                if cls.is_out_of_memory(error):
                    raise
                last_error = cls.detached_error(error)
                cls.log(f"candidate {attempt} failed ({type(error).__name__}: {error}); continuing")
                continue
            if np.isfinite(energy) and energy < best_energy:
                best_model, best_energy = model, energy
        if best_model is None:
            if last_error is not None:
                raise last_error
            raise RuntimeError(f"every candidate fit of {cls.NAME} landed on a non-finite energy")
        cls.log(f"best-of-{n_candidates} energy: {best_energy:.6f}")
        return best_model

    @classmethod
    def sample_max_cut(cls, model: Any) -> Optional[float]:
        """Read the best cut out of a fitted MaxCut model, or ``None`` when the read-out fails.

        :param model: a fitted model exposing ``get_sampled_max_cut_size()``.
        :return: the best cut weight, or ``None`` when the read-out raised.
        :rtype: Optional[float]
        :raises NotImplementedError: if the model has no implementation for the requested read-out.
        """
        try:
            cut = float(model.get_sampled_max_cut_size())
        except NotImplementedError:
            raise
        except Exception as error:
            if cls.is_out_of_memory(error):
                raise
            cls.log(f"cut read-out failed ({type(error).__name__}: {error}); recording cut=None")
            cls._last_regimes = (None, None)
            return None
        cls._last_regimes = (
            getattr(model, "cut_raw_", None),
            getattr(model, "n_1opt_flips_", None),
        )
        return cut

    @classmethod
    def last_regimes(cls) -> Dict[str, Any]:
        """The raw cut and 1-opt flip count of the read-out that just ran, ready to merge into a row.

        :return: ``{"cut_raw": ..., "n_1opt_flips": ...}``, or ``{}`` when the last read-out had no raw cut.
        :rtype: Dict[str, Any]
        """
        raw, flips = cls.__dict__.get("_last_regimes", (None, None))
        if raw is None:
            return {}
        regimes: Dict[str, Any] = {"cut_raw": float(raw)}
        if flips is not None:
            regimes["n_1opt_flips"] = int(flips)
        return regimes

    @staticmethod
    def rounding_checkpoint_list(section: Dict[str, Any], key: str = "rounding_checkpoints") -> List[int]:
        """The rounding draw counts a section asks its read-outs to record, ascending.

        :param section: the experiment's config section.
        :param key: the section key to read.
        :return: the checkpoints, ascending and de-duplicated.
        :rtype: List[int]
        :raises ValueError: if the entry is neither ``'default'`` nor a list of positive whole numbers.
        """
        from ..maxcut.rounding_trace import RoundingTrace

        spec = section.get(key)
        if spec is None:
            return []
        if isinstance(spec, str):
            if spec != "default":
                raise ValueError(f"{key} takes a list or 'default', got {spec!r}")
            return RoundingTrace.default_checkpoints()
        if any(int(value) != value for value in spec):
            raise ValueError(f"{key} entries must be whole numbers, got {spec!r}")
        points = [int(value) for value in spec]
        if any(point <= 0 for point in points):
            raise ValueError(f"{key} entries must be positive, got {spec!r}")
        return sorted(set(points))

    @staticmethod
    def attach_cut_at_budget(method_params: Dict[str, Any], model: Any) -> None:
        """Fold a read-out's recorded budget ladder into the row's ``method_params``, if it kept one.

        :param method_params: the row's extras slot, mutated in place.
        :param model: the model whose read-out just ran.
        :return: nothing.
        """
        for attribute, column in (("cut_at_budget_", "cut_at_budget"), ("cut_1opt_at_budget_", "cut_1opt_at_budget")):
            ladder = getattr(model, attribute, None)
            if ladder:
                method_params[column] = {str(budget): float(cut) for budget, cut in dict(ladder).items()}

    @staticmethod
    def fit_telemetry(model: Any, ceiling: Optional[int] = None) -> Dict[str, Any]:
        """How many gradient steps the fit actually used, and whether it stopped on its own.

        :param model: the fitted model.
        :param ceiling: the declared `n_iterations`, against which `early_stopped` is decided.
        :return: `iterations_used` and `early_stopped`, omitting either when the model cannot supply it.
        :rtype: Dict[str, Any]
        """
        used = getattr(model, "n_gradient_steps_", None)
        if used is None:
            optimum = getattr(model, "opt_", None)
            used = getattr(optimum, "nit", None) if optimum is not None else None
        if used is None or int(used) < 0:
            return {}
        telemetry: Dict[str, Any] = {"iterations_used": int(used)}
        if ceiling is not None:
            telemetry["early_stopped"] = bool(int(used) < int(ceiling))
        return telemetry

    @classmethod
    def refined_max_cut(cls, model: Any) -> Optional[float]:
        """The model's cut after 1-opt refinement, recorded beside the read-out's own cut.

        :param model: a fitted model, optionally exposing ``get_refined_max_cut_size()``.
        :return: the refined cut weight, or ``None`` when unavailable or when the read-out raised.
        :rtype: Optional[float]
        """
        refine = getattr(model, "get_refined_max_cut_size", None)
        if refine is None:
            return None
        try:
            return float(refine())
        except Exception as error:
            if cls.is_out_of_memory(error):
                raise
            cls.log(f"refined cut read-out failed ({type(error).__name__}: {error}); recording None")
            return None

    job_directory: Optional[Path] = None

    def attach_job_directory(self, directory: Optional[Path]) -> "Experiment":
        """Give this experiment the output folder of the job about to run.

        :param directory: the job's output folder.
        :return: ``self``.
        :rtype: Experiment
        """
        self.job_directory = directory
        return self

    @abstractmethod
    def expand(self, section: Dict[str, Any]) -> List[Job]:
        """Expand the experiment's config section into its job list.

        :param section: the experiment's config section.
        :return: the jobs, in a deterministic order.
        :rtype: List[Job]
        """

    @abstractmethod
    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute one job of the experiment.

        :param params: the job parameters (as produced by :meth:`expand`, JSON round-tripped).
        :return: the JSON-serializable result payload.
        :rtype: Dict[str, Any]
        """
