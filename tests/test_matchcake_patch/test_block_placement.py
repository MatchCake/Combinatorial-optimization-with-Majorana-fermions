import threading
from typing import List, Optional, Tuple

import pytest
import torch

from majorana_optimization.matchcake_patch import BlockPlacement

VARIABLE = BlockPlacement.ENVIRONMENT_VARIABLE


class TestBlockPlacement:
    """Blocks dealt to devices by cost, one worker thread per device, errors and grad mode carried back."""

    def test_partition_covers_every_block_once_in_ascending_order(self) -> None:
        placement = BlockPlacement(["cpu", "cpu", "cpu"])
        costs = [5.0, 1.0, 9.0, 2.0, 2.0, 7.0, 0.0]
        parts = placement.partition(costs)
        assert sorted(block for part in parts for block in part) == list(range(len(costs)))
        assert all(part == sorted(part) for part in parts)

    def test_partition_balances_by_the_longest_processing_time_rule(self) -> None:
        parts = BlockPlacement(["cpu", "cpu"]).partition([8.0, 7.0, 6.0, 5.0, 4.0])
        assert parts == [[0, 3, 4], [1, 2]]

    def test_partition_is_deterministic_with_ties(self) -> None:
        placement = BlockPlacement(["cpu", "cpu"])
        assert placement.partition([1.0] * 5) == placement.partition([1.0] * 5) == [[0, 2, 4], [1, 3]]

    def test_more_devices_than_blocks_leaves_some_idle(self) -> None:
        assert BlockPlacement(["cpu"] * 4).partition([1.0, 1.0]) == [[0], [1], [], []]

    def test_a_placement_needs_a_device(self) -> None:
        with pytest.raises(ValueError):
            BlockPlacement([])

    @pytest.mark.parametrize("setting", [None, "", "0", "1", "off", "none"])
    def test_a_cpu_computation_uses_one_device_unless_devices_are_named(self, setting, monkeypatch) -> None:
        if setting is None:
            monkeypatch.delenv(VARIABLE, raising=False)
        else:
            monkeypatch.setenv(VARIABLE, setting)
        assert BlockPlacement.from_environment(torch.device("cpu")) is None

    def test_named_devices_are_used_as_given(self, monkeypatch) -> None:
        monkeypatch.setenv(VARIABLE, "cpu, cpu")
        placement = BlockPlacement.from_environment(torch.device("cpu"))
        assert placement is not None and placement.devices == [torch.device("cpu"), torch.device("cpu")]

    def test_one_named_device_is_a_single_device_run(self, monkeypatch) -> None:
        monkeypatch.setenv(VARIABLE, "cpu,")
        assert BlockPlacement.from_environment(torch.device("cpu")) is None

    def test_a_cuda_computation_uses_every_visible_gpu_primary_first(self, monkeypatch) -> None:
        monkeypatch.delenv(VARIABLE, raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
        placement = BlockPlacement.from_environment(torch.device("cuda", 2))
        assert placement is not None
        assert [device.index for device in placement.devices] == [2, 0, 1, 3]
        monkeypatch.setenv(VARIABLE, "2")
        placement = BlockPlacement.from_environment(torch.device("cuda", 2))
        assert placement is not None and [device.index for device in placement.devices] == [2, 0]
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.delenv(VARIABLE, raising=False)
        assert BlockPlacement.from_environment(torch.device("cuda", 0)) is None

    @pytest.mark.parametrize("setting", ["on", "yes", "true", "auto", "all"])
    def test_an_unrecognised_word_does_not_crash_a_cuda_computation(self, setting, monkeypatch) -> None:
        monkeypatch.setenv(VARIABLE, setting)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        BlockPlacement.from_environment(torch.device("cuda", 0))

    def test_run_returns_results_in_device_order_on_separate_threads(self) -> None:
        placement = BlockPlacement(["cpu", "cpu", "cpu"])
        seen: List[Tuple[int, Optional[torch.device], List[int]]] = []
        lock = threading.Lock()
        barrier = threading.Barrier(3, timeout=30)

        def worker(device: torch.device, blocks: List[int]) -> List[int]:
            barrier.wait()
            with lock:
                seen.append((threading.get_ident(), BlockPlacement.current_device(), blocks))
            return [10 * block for block in blocks]

        results = placement.run(worker, [[0, 3], [1], [2]])
        assert results == [[0, 30], [10], [20]]
        assert len({ident for ident, _, _ in seen}) == 3
        assert all(device == torch.device("cpu") for _, device, _ in seen)
        assert BlockPlacement.current_device() is None

    def test_a_worker_error_is_raised_after_every_worker_finished(self) -> None:
        finished: List[int] = []

        def worker(device: torch.device, blocks: List[int]) -> None:
            if blocks == [0]:
                raise torch.OutOfMemoryError("CUDA out of memory")
            finished.append(blocks[0])

        with pytest.raises(torch.OutOfMemoryError):
            BlockPlacement(["cpu", "cpu", "cpu"]).run(worker, [[0], [1], [2]])
        assert sorted(finished) == [1, 2]

    @pytest.mark.parametrize("grad", [True, False])
    def test_workers_inherit_the_callers_grad_mode(self, grad) -> None:
        def worker(device: torch.device, blocks: List[int]) -> bool:
            return torch.is_grad_enabled()

        with torch.set_grad_enabled(grad):
            assert BlockPlacement(["cpu", "cpu"]).run(worker, [[0], [1]]) == [grad, grad]

    def test_an_out_of_memory_error_is_raised_before_another_devices_error(self) -> None:
        def worker(device: torch.device, blocks: List[int]) -> None:
            if blocks == [0]:
                raise ValueError("a secondary failure on the first device")
            if blocks == [1]:
                raise torch.OutOfMemoryError("CUDA out of memory")

        with pytest.raises(torch.OutOfMemoryError):
            BlockPlacement(["cpu", "cpu", "cpu"]).run(worker, [[0], [1], [2]])
