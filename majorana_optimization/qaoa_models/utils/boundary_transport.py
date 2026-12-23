from typing import List, Optional, Tuple

import pennylane as qml
from matchcake.operations import SptmCompZX, fSWAP

_BOUNDARY_TO_ADJACENT: dict = {
    ("X", "X"): ("Y", "Y", -1),
    ("X", "Y"): ("Y", "X", +1),
    ("Y", "X"): ("X", "Y", +1),
    ("Y", "Y"): ("X", "X", -1),
}

_ISING_FACTORY = {
    ("X", "X"): qml.IsingXX,
    ("Y", "Y"): qml.IsingYY,
}


def adjacent_generator(boundary_pair: Tuple[str, str]) -> Tuple[str, str, int]:
    """The adjacent-pair generator the fSWAP transport maps a boundary Pauli generator to.

    :param boundary_pair: the intended boundary generator as a Pauli pair, e.g. ``("X", "X")``.
    :return: ``(adjacent_p, adjacent_q, angle_sign)``.
    :rtype: Tuple[str, str, int]
    """
    if boundary_pair not in _BOUNDARY_TO_ADJACENT:
        raise ValueError(
            f"boundary_pair must be one of {list(_BOUNDARY_TO_ADJACENT)} (X/Y only; ZZ-type is "
            f"non-Gaussian and needs a genuine SWAP), got {boundary_pair}."
        )
    return _BOUNDARY_TO_ADJACENT[boundary_pair]


def fswap_transport_ops(first: int, last: int, reverse: bool = False) -> List[object]:
    """The fSWAP chain that carries mode ``first`` up to the position adjacent to ``last``.

    :param first: index of the mode to transport (the smaller wire of the span).
    :param last: index of the fixed mode (the larger wire of the span).
    :param reverse: if ``True``, emit the inverse (transport-back) chain.
    :return: a list of ``fSWAP`` operations.
    :rtype: List[object]
    """
    chain = [(k, k + 1) for k in range(first, last - 1)]
    if reverse:
        chain = list(reversed(chain))
    return [fSWAP(wires=[a, b]) for a, b in chain]


def fswap_transport_sptm(first: int, last: int, reverse: bool = False) -> List[object]:
    """The compiled single-operator form of the :func:`fswap_transport_ops` chain.

    :param first: index of the mode to transport (the smaller wire of the span).
    :param last: index of the fixed mode (the larger wire of the span); it is left untouched.
    :param reverse: if ``True``, emit the inverse (transport-back) operation.
    :return: a single-element list, or an empty list when the span is adjacent and there is nothing to transport.
    :rtype: List[object]
    """
    if last - first < 2:
        return []
    transport_wires = [last - 1, first] if reverse else [first, last - 1]
    return [SptmCompZX(wires=transport_wires)]


def boundary_ising_transport_ops(
    boundary_pair: Tuple[str, str],
    phi: object,
    n: int,
    wires: Optional[Tuple[int, int]] = None,
    compiled: bool = True,
) -> List[object]:
    """Compile ``IsingPQ(phi)`` on the boundary pair ``(0, n-1)`` into a Gaussian (chi=1) circuit.

    :param boundary_pair: the intended boundary generator as a Pauli pair (``X``/``Y`` only).
    :param phi: the ``Ising`` rotation angle (``qml.IsingXX`` convention ``exp(-i phi/2 PQ)``); pass ``p * phi`` for a
        parity-``p`` state.
    :param n: number of qubits; the span is ``(0, n-1)``.
    :param wires: optional explicit ``(first, last)`` span; defaults to ``(0, n-1)``.
    :param compiled: emit the transport as one :func:`fswap_transport_sptm` operation (the default) instead of the
        ``span - 1`` explicit ``fSWAP`` objects of :func:`fswap_transport_ops`.
    :return: the Gaussian op list (transport + adjacent Ising + transport-back).
    :rtype: List[object]
    """
    first, last = (0, n - 1) if wires is None else wires
    if last - first < 2:
        raise ValueError(
            f"span ({first}, {last}) is shorter than the two modes the transport needs; an adjacent "
            f"pair takes its native gate directly, with no transport and no generator conjugation."
        )
    adjacent_p, adjacent_q, sign = adjacent_generator(boundary_pair)
    if (adjacent_p, adjacent_q) not in _ISING_FACTORY:
        raise ValueError(
            f"boundary_pair {boundary_pair} maps to the mixed adjacent generator "
            f"{adjacent_p}{adjacent_q}, which has no native Ising gate; use the general Majorana "
            f"rule (adjacent_generator) with a custom matchgate. Same-type pairs (XX, YY) are supported."
        )
    factory = _ISING_FACTORY[(adjacent_p, adjacent_q)]
    transport = fswap_transport_sptm if compiled else fswap_transport_ops
    ops: List[object] = []
    ops.extend(transport(first, last))
    ops.append(factory(sign * phi, wires=[last - 1, last]))
    ops.extend(transport(first, last, reverse=True))
    return ops
