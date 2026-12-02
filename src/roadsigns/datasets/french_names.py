"""French names and meanings of the 43 sign classes (table written by Tasbih Soussi).

The table is src/roadsigns/datasets/class_map_fr.yaml. ``to_french`` turns a pipeline
result into the same result with French class names and French family names; nothing
else changes (boxes, confidences, class ids).
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import yaml

TABLE = Path(__file__).with_name("class_map_fr.yaml")
FAMILY_FR = {"prohibitory": "interdiction", "danger": "danger", "mandatory": "obligation", "other": "autre"}


@lru_cache(maxsize=1)
def load_french_names(path: str | None = None) -> dict[int, tuple[str, str]]:
    """{class_id: (French name, meaning)} for the 43 classes."""
    with Path(path or TABLE).open(encoding="utf-8") as f:
        classes = yaml.safe_load(f)["classes"]
    table = {int(i): (str(c["fr"]).strip(), str(c["signification"]).strip()) for i, c in classes.items()}
    if sorted(table) != list(range(43)) or any(not fr for fr, _ in table.values()):
        raise ValueError(f"{path or TABLE}: the 43 classes need a French name")
    return table


def french_name(class_id: int | None, english: str | None = None) -> str | None:
    if class_id is None:
        return english
    return load_french_names().get(int(class_id), (english, ""))[0]


def meaning(class_id: int | None) -> str:
    return "" if class_id is None else load_french_names().get(int(class_id), ("", ""))[1]


def family_fr(super_category: str) -> str:
    return FAMILY_FR.get(super_category, super_category)


def to_french(result):
    """Same PipelineResult, with French class and family names."""
    return replace(result, detections=[
        replace(d, class_name=french_name(d.class_id, d.class_name) if d.recognised else d.class_name,
                super_category=family_fr(d.super_category))
        for d in result.detections])
