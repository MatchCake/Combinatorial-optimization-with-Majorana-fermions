import math
from typing import Any, List, Tuple


def json_safe(value: Any, _path: str = "") -> Tuple[Any, List[str]]:
    """Replace every non-finite float in ``value`` with ``None``, reporting where they were.

    :param value: Any JSON-bound structure (dict, list, tuple, scalar).
    :param _path: Dotted path of ``value`` within the payload, used to build the report.
    :return: ``(sanitized, paths)``, where ``paths`` names every replaced value.
    :rtype: Tuple[Any, List[str]]
    """
    if isinstance(value, dict):
        replaced: List[str] = []
        out = {}
        for key, item in value.items():
            out[key], found = json_safe(item, f"{_path}.{key}" if _path else str(key))
            replaced.extend(found)
        return out, replaced
    if isinstance(value, (list, tuple)):
        replaced = []
        out_list = []
        for index, item in enumerate(value):
            sanitized, found = json_safe(item, f"{_path}[{index}]")
            out_list.append(sanitized)
            replaced.extend(found)
        return (out_list, replaced)
    if isinstance(value, bool):
        return value, []
    item_of = getattr(value, "item", None)
    if item_of is not None and not isinstance(value, (int, float, str, bytes)):
        try:
            value = item_of()
        except (TypeError, ValueError):  # pragma: no cover - a non-scalar .item(); leave it alone
            return value, []
    if isinstance(value, float) and not math.isfinite(value):
        return None, [_path or "<root>"]
    return value, []
