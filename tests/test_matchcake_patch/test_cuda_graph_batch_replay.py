import threading

import pytest
import torch

from majorana_optimization.matchcake_patch import CudaGraphBatchReplay
from tests.configs import ABSOLUTE_TOLERANCE, LOOSE_TOLERANCE, RELATIVE_TOLERANCE

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a CUDA device")


@pytest.mark.filterwarnings("error:CUDA graph capture failed")
class TestCudaGraphBatchReplay:
    """Graph replays of a batched function, against the function itself."""

    @staticmethod
    def _function(batch: torch.Tensor):
        """Several small kernels per element: a product, a reduction and an index, elements independent."""
        product = batch @ batch.transpose(-1, -2)
        largest = product.abs().reshape(product.shape[0], -1).max(dim=-1)
        return product - batch, largest.values, largest.indices

    @staticmethod
    def _long_function(batch: torch.Tensor):
        """Long enough (hundreds of kernels on a large batch) that two replays on two streams would overlap."""
        state = batch
        for _ in range(100):
            state = state @ batch.transpose(-1, -2)
            state = state / state.abs().amax(dim=(-1, -2), keepdim=True)
        return (state,)

    @staticmethod
    def _batch(length: int, size: int, seed: int, device: str = "cuda", dtype=torch.complex128) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(length, size, size, dtype=dtype, generator=generator).to(device)

    def test_the_bucket_is_the_next_power_of_two_from_the_smallest_bucket(self, monkeypatch):
        monkeypatch.setattr(CudaGraphBatchReplay, "MIN_BUCKET", 16)
        assert [CudaGraphBatchReplay.bucket(length) for length in (1, 15, 16, 17, 32, 33, 256)] == [
            16,
            16,
            16,
            32,
            32,
            64,
            256,
        ]

    def test_a_cpu_batch_runs_the_function_without_a_graph(self):
        replay = CudaGraphBatchReplay(self._function)
        batch = self._batch(5, 4, 0, device="cpu")
        obtained = replay(batch)
        for value, expected in zip(obtained, self._function(batch)):
            assert torch.equal(value, expected)
        assert replay.n_graphs == 0 and not replay.supports(batch)

    @CUDA
    @pytest.mark.parametrize("length", [1, 15, 16, 17, 100, 256, 257, 1000])
    def test_a_replay_matches_the_function_and_long_batches_run_eagerly(self, length):  # pragma: no cover
        replay = CudaGraphBatchReplay(self._function)
        batch = self._batch(length, 6, length)
        obtained = replay(batch)
        expected = self._function(batch)
        assert len(obtained) == len(expected)
        for value, reference in zip(obtained, expected):
            assert value.shape == reference.shape and value.dtype == reference.dtype
            torch.testing.assert_close(value, reference, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)
        assert replay.supports(batch) == (length <= CudaGraphBatchReplay.MAX_BATCH)
        assert replay.n_graphs == (1 if length <= CudaGraphBatchReplay.MAX_BATCH else 0)

    @CUDA
    def test_stale_rows_of_the_static_input_never_reach_the_outputs(self):  # pragma: no cover
        replay = CudaGraphBatchReplay(self._function)
        poisoned = torch.full((16, 4, 4), float("nan"), dtype=torch.complex128, device="cuda")
        replay(poisoned)
        batch = self._batch(3, 4, 1)
        for value in replay(batch):
            assert torch.isfinite(value).all()
        torch.testing.assert_close(
            replay(batch)[0], self._function(batch)[0], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )

    @CUDA
    def test_the_outputs_do_not_alias_the_static_buffers(self):  # pragma: no cover
        replay = CudaGraphBatchReplay(self._function)
        first = replay(self._batch(3, 4, 2))[0]
        kept = first.clone()
        replay(self._batch(3, 4, 3))
        assert torch.equal(first, kept)

    @CUDA
    def test_graphs_of_different_sizes_and_dtypes_share_a_pool_in_any_replay_order(self):  # pragma: no cover
        replay = CudaGraphBatchReplay(self._function)
        batches = [self._batch(5, 4, 4), self._batch(40, 8, 5), self._batch(5, 4, 6, dtype=torch.complex64)]
        for order in ([0, 1, 2], [2, 1, 0], [1, 0, 2, 1]):
            for which in order:
                torch.testing.assert_close(
                    replay(batches[which])[0],
                    self._function(batches[which])[0],
                    rtol=LOOSE_TOLERANCE,
                    atol=LOOSE_TOLERANCE,
                )
        assert replay.n_graphs == 3

    @CUDA
    def test_a_full_cache_runs_new_shapes_eagerly(self, monkeypatch):  # pragma: no cover
        monkeypatch.setattr(CudaGraphBatchReplay, "MAX_GRAPHS", 1)
        replay = CudaGraphBatchReplay(self._function)
        replay(self._batch(3, 4, 7))
        batch = self._batch(3, 6, 8)
        torch.testing.assert_close(
            replay(batch)[0], self._function(batch)[0], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )
        assert replay.n_graphs == 1

    @CUDA
    def test_a_capture_inside_an_autograd_backward_and_on_another_thread(self):  # pragma: no cover
        replay = CudaGraphBatchReplay(self._function)
        batch = self._batch(3, 4, 9)

        class Doubled(torch.autograd.Function):
            @staticmethod
            def forward(ctx, matrix):
                return matrix * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * replay(batch)[0].abs().sum()

        leaf = torch.ones(3, dtype=torch.float64, device="cuda", requires_grad=True)
        Doubled.apply(leaf).sum().backward()
        expected = self._function(batch)[0].abs().sum().expand(3)
        torch.testing.assert_close(leaf.grad, expected, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)
        results = []
        thread = threading.Thread(target=lambda: results.append(replay(self._batch(20, 4, 10))[0]))
        thread.start()
        thread.join()
        torch.testing.assert_close(
            results[0], self._function(self._batch(20, 4, 10))[0], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )

    @CUDA
    def test_under_an_outer_capture_the_function_runs_eagerly(self):  # pragma: no cover
        replay = CudaGraphBatchReplay(self._function)
        batch = self._batch(3, 4, 11)
        replay(batch)
        outer = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            outer.capture_begin()
            try:
                assert not replay.supports(batch)
                captured = replay(batch)[0]
            finally:
                outer.capture_end()
        torch.cuda.current_stream().wait_stream(stream)
        outer.replay()
        torch.testing.assert_close(captured, self._function(batch)[0], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)
        assert replay.n_graphs == 1

    @CUDA
    def test_replays_on_two_streams_are_ordered(self):  # pragma: no cover
        replay = CudaGraphBatchReplay(self._long_function)
        batches = [self._batch(200, 40, 12 + index) for index in range(4)]
        expected = [self._long_function(batch)[0] for batch in batches]
        sides = [torch.cuda.Stream() for _ in range(3)]
        for side in sides:
            side.wait_stream(torch.cuda.current_stream())
        obtained = []
        for round_index in range(8):
            stream = sides[round_index % 3] if round_index % 2 else torch.cuda.current_stream()
            with torch.cuda.stream(stream):
                obtained.append((round_index % 4, replay(batches[round_index % 4])[0]))
        for side in sides:
            torch.cuda.current_stream().wait_stream(side)
        for which, value in obtained:
            torch.testing.assert_close(value, expected[which], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)
        assert replay.n_graphs == 1

    @CUDA
    def test_matrices_above_the_size_limit_run_eagerly(self, monkeypatch):  # pragma: no cover
        monkeypatch.setattr(CudaGraphBatchReplay, "MAX_SIZE", 8)
        replay = CudaGraphBatchReplay(self._function)
        large, small = self._batch(3, 10, 16), self._batch(3, 8, 17)
        assert not replay.supports(large) and replay.supports(small)
        torch.testing.assert_close(
            replay(large)[0], self._function(large)[0], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )
        assert replay.n_graphs == 0
        replay(small)
        assert replay.n_graphs == 1 and replay.static_bytes == 16 * 8 * 8 * 16 * 2 + 16 * 8 + 16 * 8

    @CUDA
    def test_a_failed_capture_warns_once_and_runs_eagerly_from_then_on(self):  # pragma: no cover
        def refuses_capture(batch):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("not capturable")
            return (batch * 2,)

        replay = CudaGraphBatchReplay(refuses_capture)
        batch = self._batch(3, 4, 18)
        with pytest.warns(RuntimeWarning, match="capture failed"):
            obtained = replay(batch)[0]
        assert torch.equal(obtained, batch * 2)
        assert replay.capture_failed and replay.n_graphs == 0
        other = self._batch(40, 4, 19)
        assert torch.equal(replay(other)[0], other * 2)
        assert replay.n_graphs == 0

    @CUDA
    def test_an_out_of_memory_capture_turns_off_only_its_own_key(self, monkeypatch):  # pragma: no cover
        replay = CudaGraphBatchReplay(self._function)
        original = CudaGraphBatchReplay._capture

        def out_of_memory_for_size_six(self, bucket, part):
            if part.shape[-1] == 6:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
            return original(self, bucket, part)

        monkeypatch.setattr(CudaGraphBatchReplay, "_capture", out_of_memory_for_size_six)
        six, four = self._batch(3, 6, 20), self._batch(3, 4, 21)
        for _ in range(2):
            torch.testing.assert_close(
                replay(six)[0], self._function(six)[0], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
            )
        torch.testing.assert_close(
            replay(four)[0], self._function(four)[0], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )
        assert not replay.capture_failed and replay.n_graphs == 1

    @CUDA
    def test_two_host_threads_on_one_device_never_mix_their_batches(self):  # pragma: no cover
        replay = CudaGraphBatchReplay(self._long_function)
        batches = [self._batch(200, 40, 30 + index) for index in range(2)]
        expected = [self._long_function(batch)[0] for batch in batches]
        replay(batches[0])
        failures = []

        def worker(index):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.default_stream())
            with torch.cuda.stream(stream):
                for _ in range(20):
                    value = replay(batches[index])[0]
                    stream.synchronize()
                    if not torch.allclose(value, expected[index], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE):
                        failures.append(index)
                        return

        threads = [threading.Thread(target=worker, args=(index,)) for index in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not failures and replay.n_graphs == 1

    @CUDA
    def test_clear_drops_every_graph(self):  # pragma: no cover
        replay = CudaGraphBatchReplay(self._function)
        replay(self._batch(3, 4, 14))
        replay.clear()
        assert replay.n_graphs == 0
        batch = self._batch(3, 4, 15)
        torch.testing.assert_close(
            replay(batch)[0], self._function(batch)[0], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )
