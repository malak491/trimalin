from PIL import Image

from src.data.split import CLASSES
from src.vision.taco import MAPPING, crop, select_objects


def test_mapping_covers_classes_once():
    names = [n for group in MAPPING.values() for n in group]
    assert sorted(MAPPING) == CLASSES and len(names) == len(set(names))


def test_crop_with_margin_and_scale():
    image = Image.new("RGB", (500, 500))
    assert crop(image, [200, 200, 400, 400], (1000, 1000)).size == (240, 240)


def test_select_one_object_per_photo():
    coco = {
        "categories": [{"id": 1, "name": "Drink can"}, {"id": 2, "name": "Unlabeled litter"}],
        "images": [{"id": 1, "width": 500, "height": 500, "flickr_url": "u", "license": None}],
        "annotations": [{"id": i, "image_id": 1, "category_id": c, "bbox": [0, 0, 100, 100]}
                        for i, c in enumerate([1, 1, 2])],
    }
    rows = select_objects(coco)
    assert len(rows) == 1 and rows[0]["label"] == "metal"
