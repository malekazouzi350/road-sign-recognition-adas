"""French names in results and on the drawn image."""

from roadsigns.datasets.french_names import family_fr, french_name, load_french_names, meaning, to_french
from roadsigns.pipeline import PipelineResult, SignDetection, ascii_label


def test_table_loads_43_classes():
    table = load_french_names()
    assert sorted(table) == list(range(43)) and all(fr for fr, _ in table.values())


def test_to_french_changes_only_the_names():
    stop = SignDetection((1, 2, 30, 40), 0.9, "other", 14, "Stop", 0.99, 14, True, True)
    unsure = SignDetection((50, 2, 80, 40), 0.8, "prohibitory", None, None, 0.3, 2, False, True)
    fr = to_french(PipelineResult([stop, unsure], (100, 100), {"total": 1.0}))
    a, b = fr.detections
    assert a.class_name == french_name(14) and a.box == stop.box and a.cnn_conf == stop.cnn_conf
    assert b.class_name is None and b.super_category == "interdiction" and b.label == "interdiction (?)"
    assert family_fr("mandatory") == "obligation"
    assert meaning(14)


def test_labels_drawn_by_opencv_have_no_accents():
    assert ascii_label("Cédez le passage à droite") == "Cedez le passage a droite"
    assert ascii_label("Stop (0.99)") == "Stop (0.99)"
