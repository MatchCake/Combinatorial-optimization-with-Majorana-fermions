from typing import Dict

from .chordal_cycle_graph_instance import ChordalCycleGraphInstance  # noqa: F401
from .dense_graph_instance import DenseGraphInstance  # noqa: F401
from .graph_instance import GraphInstance  # noqa: F401
from .sparse_graph_instance import SparseGraphInstance  # noqa: F401

GRAPH_REGISTRY: Dict[str, type] = {
    ChordalCycleGraphInstance.NAME: ChordalCycleGraphInstance,
    DenseGraphInstance.NAME: DenseGraphInstance,
    SparseGraphInstance.NAME: SparseGraphInstance,
}
