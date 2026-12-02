"""Checks the French sign table (src/roadsigns/datasets/class_map_fr.yaml).

Run `pytest tests/test_class_map_fr.py -q` while filling the table: the error message lists
the classes that still need a French name or meaning.
"""

from pathlib import Path

import yaml

from roadsigns.datasets.gtsdb import CLASS_NAMES

TABLE = Path(__file__).resolve().parents[1] / "src/roadsigns/datasets/class_map_fr.yaml"


def load():
    with TABLE.open(encoding="utf-8") as f:
        return yaml.safe_load(f)["classes"]


def test_table_has_the_43_classes_with_the_project_english_names():
    classes = load()
    assert sorted(classes) == list(range(43))
    wrong = [i for i in range(43) if classes[i]["en"] != CLASS_NAMES[i]]
    assert not wrong, f"'en' modified for classes {wrong}: do not change it"


def test_every_class_has_a_french_name_and_meaning():
    classes = load()
    missing = [f"{i} ({classes[i]['en']})" for i in range(43)
               if not str(classes[i].get("fr") or "").strip()
               or not str(classes[i].get("signification") or "").strip()]
    assert not missing, "French name or meaning still empty for: " + ", ".join(missing)
