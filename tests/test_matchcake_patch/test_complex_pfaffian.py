import pytest
import torch
import torch_pfaffian

from majorana_optimization.matchcake_patch.complex_pfaffian import signed_pfaffian_complex


def _skew(batch: int, size: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    raw = torch.randn(batch, size, size, dtype=torch.complex128, generator=generator)
    return raw - raw.transpose(-1, -2)


class TestSignedPfaffianComplex:
    """The dtype-only-cast wrapper: TorchPfaffian's signed Pfaffian, always complex, chunked on request."""

    def test_the_values_are_torch_pfaffians(self) -> None:
        matrix = _skew(7, 6, 0)
        torch.testing.assert_close(signed_pfaffian_complex(matrix), torch_pfaffian.pfaffian(matrix, sign=True))

    @pytest.mark.parametrize("chunk_size", [1, 3, 7, 100])
    def test_chunking_does_not_change_the_values(self, chunk_size: int) -> None:
        matrix = _skew(7, 6, 1).reshape(7, 1, 6, 6)
        torch.testing.assert_close(
            signed_pfaffian_complex(matrix, chunk_size=chunk_size), signed_pfaffian_complex(matrix)
        )

    def test_an_all_real_result_stays_complex(self) -> None:
        matrix = _skew(3, 6, 2)
        matrix[:, 0, :] = 0.0
        matrix[:, :, 0] = 0.0
        result = signed_pfaffian_complex(matrix)
        assert result.dtype == torch.complex128
        assert torch.equal(result, torch.zeros(3, dtype=torch.complex128))

    def test_a_real_input_is_computed_in_the_complex_dtype(self) -> None:
        matrix = _skew(2, 4, 3).real.contiguous()
        assert signed_pfaffian_complex(matrix).dtype == torch.complex128
