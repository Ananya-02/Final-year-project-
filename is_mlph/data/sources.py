"""One id per source photo, shared by all datasets, so that splits can be checked for real overlap."""
import re


def coco_id(value: str | int) -> str:
    """'000000000042', '42' and 42 are the same COCO photo."""
    return f"coco_{int(value)}"


def sagid_source_id(src_path: str) -> str:
    """sagid\\train\\coco\\original\\000000000042.jpg -> coco_42

    RAISE names end in _Q<number>. That part is dropped, so copies of one photo saved with different
    numbers get the same id. If the number means something else, this only removes a few extra images.
    """
    parts = src_path.replace("\\", "/").split("/")
    origin, stem = parts[2], parts[-1].rsplit(".", 1)[0]
    if origin == "coco":
        return coco_id(stem)
    if origin == "raise":
        return "raise_" + re.sub(r"_Q\d+$", "", stem)
    return f"{origin}_{stem}"
