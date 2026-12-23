import gc

import pytest
import torch

from majorana_optimization.host_page_lock import HostPageLock


class TestHostPageLock:
    @pytest.mark.skipif(torch.cuda.is_available(), reason="the no-CUDA behaviour")
    def test_without_cuda_the_tensor_is_returned_untouched(self) -> None:
        tensor = torch.arange(12, dtype=torch.float64)
        locked = HostPageLock.lock(tensor)
        assert locked is tensor
        assert not locked.is_pinned()
        assert torch.equal(locked, torch.arange(12, dtype=torch.float64))

    def test_a_tensor_off_the_host_is_refused(self) -> None:
        with pytest.raises(ValueError, match="host"):
            HostPageLock.lock(torch.empty(4, device="meta"))

    def test_zeros_like_takes_the_source_layout_on_the_host(self) -> None:
        """The bank must keep a QR factor's column-major layout (see GammaMeanField._bank_orbitals)."""
        column_major = torch.linalg.qr(torch.randn(8, 4, dtype=torch.float64)).Q
        zeros = HostPageLock.zeros_like(column_major)
        assert zeros.device.type == "cpu"
        assert zeros.stride() == column_major.stride()
        assert zeros.dtype == column_major.dtype
        assert torch.count_nonzero(zeros) == 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="page-locking needs a CUDA device")
    def test_the_lock_is_exact_and_lasts_as_long_as_any_view(self) -> None:
        """Locked in place (no copy, nothing from torch's pinned pool); a view keeps its base, and so the lock."""
        tensor = torch.ones(3 * (1 << 20) + 7, dtype=torch.float64)
        address = tensor.data_ptr()
        owned = torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)
        locked = HostPageLock.lock(tensor)
        assert locked is tensor and locked.data_ptr() == address
        assert locked.is_pinned()
        assert torch.cuda.host_memory_stats().get("allocated_bytes.current", 0) == owned
        survivor = tensor[:5]
        del tensor, locked
        gc.collect()
        assert survivor.is_pinned()
        assert torch.equal(survivor, torch.ones(5, dtype=torch.float64))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="page-locking needs a CUDA device")
    def test_the_lock_is_released_with_the_last_reference(self) -> None:
        """Unregistered before the storage is freed: unregistering the address again is refused as not registered."""
        tensor = HostPageLock.lock(torch.ones(1 << 20, dtype=torch.float64))
        address = tensor.data_ptr()
        del tensor
        gc.collect()
        status = torch.cuda.cudart().cudaHostUnregister(address)
        HostPageLock._consume_last_cuda_error()
        assert int(status[0] if isinstance(status, tuple) else status) != 0
