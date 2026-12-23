import ctypes
import weakref

import torch


class HostPageLock:
    """Page-lock a host tensor's own memory in place (``cudaHostRegister``), no more than the pages it spans."""

    @staticmethod
    def lock(tensor: torch.Tensor) -> torch.Tensor:
        """Page-lock ``tensor``'s storage in place, if a CUDA device is present and it is not pinned already.

        :param tensor: A host tensor.
        :return: ``tensor`` itself, page-locked when the registration succeeded.
        :rtype: torch.Tensor
        :raises ValueError: If ``tensor`` is not on the host.
        """
        if tensor.device.type != "cpu":
            raise ValueError(f"only host memory can be page-locked, got a tensor on {tensor.device}")
        if torch.cuda.is_available() and not tensor.is_pinned() and tensor.untyped_storage().nbytes() > 0:
            HostPageLock._register(tensor)  # pragma: no cover -- needs a CUDA device
        return tensor

    @staticmethod
    def zeros_like(tensor: torch.Tensor) -> torch.Tensor:
        """A zero-filled host copy of ``tensor``'s layout, touched by the host before it is locked.

        :param tensor: The tensor whose shape, dtype and memory layout to take, on any device.
        :return: A new host tensor of zeros, page-locked when CUDA is present.
        :rtype: torch.Tensor
        """
        return HostPageLock.lock(torch.zeros_like(tensor, device="cpu"))

    @staticmethod
    def _register(tensor: torch.Tensor) -> None:  # pragma: no cover -- needs a CUDA device
        """Register ``tensor``'s storage with the CUDA driver and tie its release to ``tensor``'s collection.

        :param tensor: The host tensor whose storage to page-lock.
        """
        storage = tensor.untyped_storage()
        cudart = torch.cuda.cudart()
        status = cudart.cudaHostRegister(storage.data_ptr(), storage.nbytes(), 0)
        if int(status[0] if isinstance(status, tuple) else status) != 0:
            HostPageLock._consume_last_cuda_error()
            return
        release = weakref.finalize(tensor, cudart.cudaHostUnregister, storage.data_ptr())
        release.atexit = False

    @staticmethod
    def _consume_last_cuda_error() -> None:  # pragma: no cover -- needs a CUDA device
        """Reset the CUDA runtime's pending error, through the libcudart this process already loaded."""
        with open("/proc/self/maps") as maps:
            paths = {line.split()[-1] for line in maps if "libcudart.so" in line and line.split()[-1].startswith("/")}
        for path in sorted(paths):
            ctypes.CDLL(path).cudaGetLastError()
