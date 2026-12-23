import threading
import warnings
from typing import Callable, Dict, Set, Tuple

import torch


class CudaGraphBatchReplay:
    """A batched function of square CUDA matrices, replayed from CUDA graphs captured once per batch bucket."""

    MIN_BUCKET: int = 16
    MAX_BATCH: int = 256
    MAX_SIZE: int = 64
    MAX_GRAPHS: int = 512

    @classmethod
    def bucket(cls, length: int) -> int:
        """The batch length of the graph that replays ``length`` matrices.

        :param length: the batch length, positive.
        :return: the smallest power of two ``>= length`` and ``>= MIN_BUCKET``.
        :rtype: int
        """
        return max(cls.MIN_BUCKET, 1 << (length - 1).bit_length())

    def __init__(self, function: Callable[[torch.Tensor], Tuple[torch.Tensor, ...]]) -> None:
        """Wrap ``function``; nothing is captured before the first CUDA call.

        :param function: maps a ``(b, n, n)`` CUDA batch to a tuple of ``(b, ...)`` tensors, batch elements independent;
            it is called under ``torch.no_grad()`` and may not change its input.
        """
        self._function = function
        self._graphs: Dict[
            Tuple[int, int, torch.dtype, int], Tuple[torch.cuda.CUDAGraph, torch.Tensor, Tuple[torch.Tensor, ...]]
        ] = {}
        self._pools: Dict[int, Tuple[int, int]] = {}
        self._capture_streams: Dict[int, torch.cuda.Stream] = {}
        self._replay_streams: Dict[int, torch.cuda.Stream] = {}
        self._capture_failed = False
        self._locks: Dict[int, threading.Lock] = {}
        self._eager_keys: Set[Tuple[int, int, torch.dtype, int]] = set()

    def __call__(self, batch: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """The function of ``batch``, from the captured graphs where :meth:`supports` holds.

        :param batch: ``(B, n, n)`` matrices.
        :return: the function's outputs, ``(B, ...)`` each, not aliasing any static buffer.
        :rtype: Tuple[torch.Tensor, ...]
        """
        if not self.supports(batch):
            with torch.no_grad():
                return tuple(self._function(batch))
        lock = self._locks.setdefault(int(batch.device.index), threading.Lock())  # pragma: no cover
        with lock, torch.no_grad(), torch.cuda.device(batch.device):  # pragma: no cover
            self._order_after_previous_stream(batch.device)
            return self._run(batch)

    def clear(self) -> None:
        """Drop every captured graph, its static buffers and its memory pool, and allow captures again."""
        if self._graphs:  # pragma: no cover
            torch.cuda.synchronize()
        self._graphs.clear()
        self._pools.clear()
        self._replay_streams.clear()
        self._eager_keys.clear()
        self._capture_failed = False

    def supports(self, batch: torch.Tensor) -> bool:
        """Whether ``batch`` goes through the graphs: a ``(B, n, n)`` CUDA batch, ``0 < B <= MAX_BATCH`` and ``0 < n <=
        MAX_SIZE``, outside any capture.

        :param batch: the batch.
        :return: True when it is replayed.
        :rtype: bool
        """
        if not batch.is_cuda or batch.dim() != 3:
            return False
        if not 0 < batch.shape[0] <= self.MAX_BATCH or not 0 < batch.shape[-1] <= self.MAX_SIZE:
            return False
        with torch.cuda.device(batch.device):  # pragma: no cover
            return not torch.cuda.is_current_stream_capturing()

    def _capture(
        self, bucket: int, part: torch.Tensor
    ) -> Tuple[torch.cuda.CUDAGraph, torch.Tensor, Tuple[torch.Tensor, ...]]:  # pragma: no cover
        """Capture the function on a ``(bucket, n, n)`` static input of ``part``'s size, dtype and device.

        :param bucket: the batch length of the graph.
        :param part: the batch that needs it (its matrices are the warm-up input).
        :return: the graph, its static input and its static outputs.
        :rtype: Tuple[torch.cuda.CUDAGraph, torch.Tensor, Tuple[torch.Tensor, ...]]
        """
        device = part.device
        index = int(device.index)
        size = int(part.shape[-1])
        static_input = torch.zeros((bucket, size, size), dtype=part.dtype, device=device)
        static_input[: int(part.shape[0])].copy_(part)
        stream = self._capture_streams.get(index)
        if stream is None:
            stream = torch.cuda.Stream(device)
            self._capture_streams[index] = stream
        pool = self._pools.get(index)
        if pool is None:
            pool = torch.cuda.graph_pool_handle()
            self._pools[index] = pool
        stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            self._function(static_input)
            stream.synchronize()
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                static_outputs = tuple(self._function(static_input))
            finally:
                graph.capture_end()
        torch.cuda.current_stream(device).wait_stream(stream)
        return graph, static_input, static_outputs

    def _order_after_previous_stream(self, device: torch.device) -> None:  # pragma: no cover
        """Make the current stream wait for the device's previous replay stream when they differ.

        :param device: the batch's device.
        """
        index = int(device.index)
        current = torch.cuda.current_stream(device)
        previous = self._replay_streams.get(index)
        if previous is not None and previous != current:
            current.wait_stream(previous)
        self._replay_streams[index] = current

    def _run(self, part: torch.Tensor) -> Tuple[torch.Tensor, ...]:  # pragma: no cover
        """The function of a supported batch, replayed when its graph exists or can still be captured.

        :param part: ``(B, n, n)``, ``B`` at most :attr:`MAX_BATCH`.
        :return: the outputs, cloned out of the static outputs when replayed.
        :rtype: Tuple[torch.Tensor, ...]
        """
        length, size = int(part.shape[0]), int(part.shape[-1])
        bucket = self.bucket(length)
        key = (bucket, size, part.dtype, int(part.device.index))
        entry = self._graphs.get(key)
        if entry is None:
            if self._capture_failed or key in self._eager_keys or len(self._graphs) >= self.MAX_GRAPHS:
                return tuple(self._function(part))
            try:
                entry = self._capture(bucket, part)
            except torch.cuda.OutOfMemoryError:
                self._eager_keys.add(key)
                return tuple(self._function(part))
            except RuntimeError as error:
                self._capture_failed = True
                warnings.warn(f"CUDA graph capture failed, running eagerly from now on: {error}", RuntimeWarning)
                return tuple(self._function(part))
            self._graphs[key] = entry
        graph, static_input, static_outputs = entry
        static_input[:length].copy_(part)
        graph.replay()
        return tuple(output[:length].clone() for output in static_outputs)

    @property
    def static_bytes(self) -> int:
        """The bytes of all static inputs and outputs (the pool's intermediates come on top).

        :return: the total.
        :rtype: int
        """
        return sum(
            static_input.nbytes + sum(output.nbytes for output in static_outputs)
            for _, static_input, static_outputs in self._graphs.values()
        )

    @property
    def capture_failed(self) -> bool:
        """Whether a capture failed (no further captures are attempted).

        :return: the flag.
        :rtype: bool
        """
        return self._capture_failed

    @property
    def n_graphs(self) -> int:
        """The number of captured graphs.

        :return: the count.
        :rtype: int
        """
        return len(self._graphs)
