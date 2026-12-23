import os
import threading
from typing import Callable, List, Optional, Sequence, TypeVar

import torch

_Result = TypeVar("_Result")


class BlockPlacement:
    """Independent blocks of work spread over several devices, one worker thread per device.

    :param devices: the devices to use, the primary one first.
    """

    ENVIRONMENT_VARIABLE = "MAJORANA_STREAM_DEVICES"
    _local = threading.local()

    @staticmethod
    def current_device() -> Optional[torch.device]:
        """The device of the calling worker thread, or ``None`` outside a worker.

        :return: the worker's device.
        :rtype: Optional[torch.device]
        """
        return getattr(BlockPlacement._local, "device", None)

    @classmethod
    def from_environment(cls, primary: object) -> Optional["BlockPlacement"]:
        """The placement ``MAJORANA_STREAM_DEVICES`` asks for, given the device the computation lives on.

        :param primary: the device of the computation's inputs.
        :return: a placement over at least two devices, or ``None`` for a single-device run.
        :rtype: Optional[BlockPlacement]
        """
        primary_device = torch.device(primary) if primary is not None else torch.device("cpu")
        setting = os.environ.get(cls.ENVIRONMENT_VARIABLE, "").strip().lower()
        if setting in ("0", "1", "off", "none", "false", "no"):
            return None
        if "," in setting:
            devices = [torch.device(name.strip()) for name in setting.split(",") if name.strip()]
        elif primary_device.type != "cuda" or not torch.cuda.is_available():
            return None
        else:
            count = torch.cuda.device_count()
            if setting.isdigit():
                count = min(count, int(setting))
            elif setting not in ("", "on", "yes", "true", "auto", "all"):
                import warnings

                warnings.warn(f"{cls.ENVIRONMENT_VARIABLE}={setting!r} not understood; using every visible GPU")
            first = primary_device.index if primary_device.index is not None else torch.cuda.current_device()
            devices = [torch.device("cuda", first)] + [
                torch.device("cuda", index) for index in range(torch.cuda.device_count()) if index != first
            ]
            devices = devices[:count]
        return cls(devices) if len(devices) > 1 else None

    def __init__(self, devices: Sequence[object]) -> None:
        self._devices = [torch.device(device) for device in devices]
        if not self._devices:
            raise ValueError("a placement needs at least one device")

    def __repr__(self) -> str:
        return f"{type(self).__name__}({[str(device) for device in self._devices]})"

    def partition(self, costs: Sequence[float]) -> List[List[int]]:
        """Deal the blocks to the devices by the longest-processing-time rule.

        :param costs: the estimated cost of every block (any positive scale).
        :return: per device (in :attr:`devices` order), its block indices in ascending order.
        :rtype: List[List[int]]
        """
        loads = [0.0] * len(self._devices)
        parts: List[List[int]] = [[] for _ in self._devices]
        for block in sorted(range(len(costs)), key=lambda index: (-float(costs[index]), index)):
            target = min(range(len(loads)), key=lambda index: (loads[index], index))
            parts[target].append(block)
            loads[target] += max(float(costs[block]), 0.0)
        return [sorted(part) for part in parts]

    def run(self, worker: Callable[[torch.device, List[int]], _Result], parts: Sequence[List[int]]) -> List[_Result]:
        """Run ``worker(device, blocks)`` for every device at once and return the results in device order.

        :param worker: the work of one device.
        :param parts: per device, its blocks (the output of :meth:`partition`).
        :return: the workers' results, in device order.
        :rtype: List[_Result]
        """
        results: List[Optional[_Result]] = [None] * len(self._devices)
        errors: List[Optional[BaseException]] = [None] * len(self._devices)
        grad_enabled = torch.is_grad_enabled()

        def target(slot: int) -> None:
            device = self._devices[slot]
            BlockPlacement._local.device = device
            try:
                with torch.set_grad_enabled(grad_enabled):
                    if device.type == "cuda":
                        with torch.cuda.device(device):
                            results[slot] = worker(device, list(parts[slot]))
                    else:
                        results[slot] = worker(device, list(parts[slot]))
            except BaseException as error:  # noqa: BLE001 -- re-raised in the caller after every join
                errors[slot] = error
            finally:
                BlockPlacement._local.device = None

        threads = [threading.Thread(target=target, args=(slot,), daemon=True) for slot in range(len(self._devices))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        failures = [error for error in errors if error is not None]
        failures.sort(key=lambda error: not isinstance(error, (torch.OutOfMemoryError, MemoryError)))
        if failures:
            raise failures[0]
        return [result for result in results]  # type: ignore[misc]

    @property
    def devices(self) -> List[torch.device]:
        """The devices, the primary one first.

        :return: the devices.
        :rtype: List[torch.device]
        """
        return list(self._devices)
