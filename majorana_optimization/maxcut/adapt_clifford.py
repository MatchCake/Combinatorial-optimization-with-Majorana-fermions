import time
from typing import Any, List, Optional, Tuple

import numpy as np
import stim  # type: ignore[import-untyped]

from .max_cut_solution import MaxCutSolution
from .one_opt_refinement import OneOptRefinement
from .rounding_budget import RoundingBudget


class AdaptClifford:
    """ADAPT-Clifford MaxCut: a stabilizer-circuit heuristic that greedily entangles the highest-gradient node pair.

    :param random_state: Seed for the greedy tie-breaking draws and the terminal measurement.
    :param n_roundings: The number of terminal measurements.
    """

    def __init__(self, random_state: int = 0, n_roundings: int = 1) -> None:
        self.random_state = random_state
        self.n_roundings = n_roundings
        self.budget = RoundingBudget(n_roundings)
        self.n_roundings_spent_: Optional[int] = None
        self.rounding_marginal_: Optional[float] = None
        self._n_drawn: int = 0

    def solve(self, adjacency: np.ndarray) -> MaxCutSolution:
        """Run the ADAPT-Clifford construction and read out the cut at the configured budget.

        :param adjacency: Dense symmetric weighted adjacency ``W``.
        :return: The ADAPT-Clifford solution (definite-assignment energy, wall-time).
        :rtype: MaxCutSolution
        """
        start = time.perf_counter()
        n_nodes = adjacency.shape[0]
        self._n_drawn = 0
        rng_state = np.random.get_state()
        np.random.seed(int(self.random_state))
        try:
            simulator = self._build_circuit(adjacency)
        finally:
            np.random.set_state(rng_state)
        spins, energy, self.n_roundings_spent_, self.rounding_marginal_ = self.budget.run(
            lambda count: self._best_of(simulator, adjacency, count)
        )
        refined_spins, refined_energy, n_flips = OneOptRefinement().refine(adjacency, spins)
        total_weight = 0.5 * float(adjacency.sum())
        return MaxCutSolution(
            method="ADAPT-Clifford",
            n_nodes=int(n_nodes),
            seed=int(self.random_state),
            energy_per_node=energy / n_nodes,
            eps_per_node=energy / n_nodes,
            cut_size=0.5 * (total_weight - energy),
            wall_time=time.perf_counter() - start,
            eps_per_node_1opt=refined_energy / n_nodes,
            cut_size_1opt=0.5 * (total_weight - refined_energy),
            n_1opt_flips=n_flips,
        )

    def _best_of(self, simulator: "stim.TableauSimulator", adjacency: np.ndarray, n_draws: int) -> Tuple[Any, float]:
        """The deepest cut among ``n_draws`` fresh terminal measurements of the built stabilizer state.

        :param simulator: The built stabilizer state, left unmeasured.
        :param adjacency: Dense symmetric weighted adjacency ``W``.
        :param n_draws: How many measurements to draw.
        :return: The best ``(spins, energy)`` among them; the energy is minimized, so this is the deepest cut.
        :rtype: Tuple[Any, float]
        """
        n_nodes = adjacency.shape[0]
        best_spins, best_energy = None, float("inf")
        for _ in range(max(1, int(n_draws))):
            drawn = (
                simulator.copy(copy_rng=True)
                if self._n_drawn == 0
                else simulator.copy(seed=(int(self.random_state) + self._n_drawn) % (2**63))
            )
            self._n_drawn += 1
            bits = np.asarray(drawn.measure_many(*range(n_nodes)), dtype=np.float64)
            spins = 1.0 - 2.0 * bits
            energy = 0.5 * float(spins @ adjacency @ spins)
            if energy < best_energy:
                best_spins, best_energy = spins, energy
        return best_spins, best_energy

    def _build_circuit(self, adjacency: np.ndarray) -> "stim.TableauSimulator":
        """Build the ADAPT-Clifford stabilizer circuit greedily, leaving the final state unmeasured.

        :param adjacency: Dense symmetric weighted adjacency ``W``.
        :return: The simulator holding the final stabilizer state.
        :rtype: stim.TableauSimulator
        """
        n_nodes = adjacency.shape[0]
        circuit = stim.TableauSimulator(seed=int(self.random_state))
        circuit.h(*range(n_nodes))
        seed_qubit = 1
        if not np.count_nonzero(adjacency[:, seed_qubit]):
            seed_qubit = int(np.flatnonzero(np.count_nonzero(adjacency, axis=0))[0])
        circuit.z(seed_qubit)
        active_k: List[int] = []
        active_j: List[int] = []
        inactive = list(range(n_nodes))
        gradient = np.zeros(n_nodes, dtype=np.float64)
        for step in range(n_nodes - 1):
            if step == 0:
                partner = int(np.random.choice(adjacency[:, seed_qubit].nonzero()[0]))
                first, second = seed_qubit, partner
                active_j.append(partner)
                active_k.append(seed_qubit)
                inactive.remove(partner)
                inactive.remove(seed_qubit)
                gradient -= adjacency[seed_qubit]
                gradient += adjacency[partner]
            else:
                side, partner, _ = self._max_gradient_node(inactive, gradient)
                if side == "k":
                    first, second = partner, seed_qubit
                    active_k.append(partner)
                    gradient -= adjacency[partner]
                else:
                    first, second = partner, active_j[0]
                    active_j.append(partner)
                    gradient += adjacency[partner]
                inactive.remove(partner)
            self._add_yz_entangler(first, second, circuit)
        return circuit

    def _max_gradient_node(self, inactive: List[int], gradient: np.ndarray) -> Tuple[str, int, float]:
        """Inactive node with the largest absolute partition gradient and the partition it joins.

        :param inactive: Indices of nodes not yet entangled.
        :param gradient: Running gradient over all nodes.
        :return: The partition label (``"k"`` or ``"j"``), the chosen node, and its gradient.
        :rtype: Tuple[str, int, float]
        """
        gradients_k = gradient[inactive]
        gradients_j = -1.0 * np.array(gradients_k)
        position_k = int(np.argmax(gradients_k))
        position_j = int(np.argmax(gradients_j))
        if gradients_k[position_k] > gradients_j[position_j]:
            return "k", inactive[position_k], float(gradients_k[position_k])
        if gradients_k[position_k] < gradients_j[position_j]:
            return "j", inactive[position_j], float(gradients_j[position_j])
        if np.random.choice([1, 2]) == 1:
            return "k", inactive[position_k], float(gradients_k[position_k])
        return "j", inactive[position_j], float(gradients_j[position_j])

    def _add_yz_entangler(self, first: int, second: int, circuit: "stim.TableauSimulator") -> None:
        """Apply the ``exp(i pi/4 YZ)`` Clifford entangler to ``(first, second)``.

        :param first: First qubit index.
        :param second: Second qubit index.
        :param circuit: The stabilizer circuit being built.
        """
        circuit.s_dag(first)
        circuit.h(second)
        circuit.cnot(first, second)
        circuit.z(first)
        circuit.h_yz(first)
        circuit.cnot(first, second)
        circuit.s(first)
        circuit.h(second)
