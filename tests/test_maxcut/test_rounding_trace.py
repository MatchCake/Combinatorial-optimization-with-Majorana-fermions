import numpy as np
import torch

from majorana_optimization.maxcut import DenseMaxCutInstance, RoundingTrace


def _batches(n_nodes: int, n_batches: int, batch: int, seed: int) -> list:
    """Hyperplane-rounding-shaped batches: ``(energies, sides)`` of random sign assignments on one instance.

    :param n_nodes: the instance size.
    :param n_batches: how many batches.
    :param batch: assignments per batch.
    :param seed: the stream.
    :return: the batches, in draw order.
    :rtype: list
    """
    adjacency = DenseMaxCutInstance(n_nodes, seed).adjacency
    rng = np.random.RandomState(seed)
    batches = []
    for _ in range(n_batches):
        sides = np.sign(rng.standard_normal((n_nodes, batch)))
        energies = 0.5 * (sides * (adjacency @ sides)).sum(axis=0)
        batches.append((energies, sides))
    return batches


class TestRoundingTrace:
    """Tests of the rounding trace."""

    CHECKPOINTS = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144]

    def test_a_device_initial_assignment_is_refined_through_the_host(self) -> None:
        """The deterministic candidate is stored as it arrived; on a GPU model that is a CUDA tensor."""

        class _DeviceOnly(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func in (torch.Tensor.numpy, torch.Tensor.__array__):
                    raise TypeError("can't convert cuda:0 device type tensor to numpy")
                result = super().__torch_function__(func, types, args, kwargs or {})
                if func is torch.Tensor.cpu and isinstance(result, torch.Tensor):
                    return result.as_subclass(torch.Tensor)
                return result

        adjacency = DenseMaxCutInstance(7, 4).adjacency
        initial = np.sign(np.random.RandomState(4).standard_normal(7))
        initial_energy = 0.5 * float(initial @ adjacency @ initial)
        worse = np.full(3, initial_energy + 1.0)
        draws = np.ones((7, 3))
        device = RoundingTrace(
            [1, 3], initial_energy=initial_energy, initial_sides=torch.as_tensor(initial).as_subclass(_DeviceOnly)
        )
        host = RoundingTrace([1, 3], initial_energy=initial_energy, initial_sides=initial)
        for trace in (device, host):
            trace.observe(worse, sides=draws)
        total = 0.5 * float(adjacency.sum())
        assert device.refined_cuts(adjacency, total) == host.refined_cuts(adjacency, total)
        assert len(host.refined_cuts(adjacency, total)) == 2
