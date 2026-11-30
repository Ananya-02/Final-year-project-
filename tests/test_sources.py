"""Source ids must match across file names and datasets."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.sources import coco_id, sagid_source_id  # noqa: E402


def test_coco_ids_match_across_datasets():
    assert sagid_source_id("sagid\\train\\coco\\original\\000000000042.jpg") == coco_id("42") == coco_id(42)


def test_raise_quality_suffix_is_ignored():
    a = sagid_source_id("sagid\\train\\raise\\original\\r49ed701et_Q62.jpg")
    b = sagid_source_id("sagid\\val\\raise\\original\\r49ed701et_Q90.jpg")
    assert a == b == "raise_r49ed701et"


def test_openimages_id_is_kept():
    assert sagid_source_id("sagid\\test\\openimages\\original\\bfddc7d975245299.png") == \
        "openimages_bfddc7d975245299"
