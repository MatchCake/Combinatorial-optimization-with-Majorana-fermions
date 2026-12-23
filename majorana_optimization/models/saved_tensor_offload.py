import contextlib
from typing import Any, Optional, Tuple, Union

import torch

_Packed = Union[torch.Tensor, Tuple[torch.Tensor, int], Tuple[torch.device, torch.Tensor]]


class SavedTensorOffload(contextlib.AbstractContextManager):
    """Autograd's saved tensors kept on the GPU up to a byte budget, the rest copied to pinned host memory.

    :param budget_bytes: the bytes of saved tensors to keep on the device; ``0`` offloads them all.
    :param device_type: the device type whose saved tensors are managed (others are left alone).
    """

    @staticmethod
    def _unpack(packed: _Packed) -> torch.Tensor:
        """The saved tensor back on its device.

        :param packed: the output of :meth:`_pack`.
        :return: the tensor.
        :rtype: torch.Tensor
        """
        if isinstance(packed, tuple) and isinstance(packed[0], torch.device):
            device, host = packed
            return host.to(device, non_blocking=True)
        if isinstance(packed, tuple):
            tensor, version = packed
            if tensor._version != version:
                raise RuntimeError(
                    "one of the variables needed for gradient computation has been modified by an inplace operation "
                    f"(saved at version {version}, now {tensor._version})"
                )
            return tensor
        return packed

    @classmethod
    def for_device(cls, device: torch.device, fraction: float = 0.5) -> "SavedTensorOffload":
        """A budget of ``fraction`` of the memory free on ``device`` now (the rest is the forward's working room).

        :param device: the CUDA device of the model.
        :param fraction: the share of the free memory the saved tensors may keep.
        :return: the offload context.
        :rtype: SavedTensorOffload
        """
        free, _ = torch.cuda.mem_get_info(device)
        return cls(int(fraction * free))

    def __init__(self, budget_bytes: int, device_type: str = "cuda") -> None:
        self._budget = max(0, int(budget_bytes))
        self._device_type = str(device_type)
        self._kept = 0
        self._offloaded = 0
        self._hooks: Optional[contextlib.AbstractContextManager] = None

    def __enter__(self) -> "SavedTensorOffload":
        self._hooks = torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)
        self._hooks.__enter__()
        return self

    def __exit__(self, *exc_info: Any) -> Optional[bool]:
        hooks, self._hooks = self._hooks, None
        return hooks.__exit__(*exc_info) if hooks is not None else None

    def __repr__(self) -> str:
        return f"{type(self).__name__}(budget={self._budget}, kept={self._kept}, offloaded={self._offloaded})"

    def _pack(self, tensor: torch.Tensor) -> _Packed:
        """Keep a saved tensor in place while the budget allows, else copy it to pinned host memory.

        :param tensor: the tensor autograd saves.
        :return: ``(tensor, its version)`` when kept, ``(device, host copy)`` when offloaded.
        :rtype: Union[torch.Tensor, Tuple[torch.device, torch.Tensor]]
        """
        if tensor.device.type != self._device_type:
            return tensor
        nbytes = tensor.numel() * tensor.element_size()
        if self._kept + nbytes <= self._budget:
            self._kept += nbytes
            return tensor, tensor._version
        pinned = torch.cuda.is_available()
        host = torch.empty(tensor.size(), dtype=tensor.dtype, layout=tensor.layout, pin_memory=pinned)
        host.copy_(tensor.resolve_conj().resolve_neg())
        self._offloaded += nbytes
        return tensor.device, host
