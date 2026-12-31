import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.split import CLASSES, assign_splits, build_split, find_root, group_duplicates


@pytest.fixture
def fake_data(tmp_path):
    rng = np.random.default_rng(0)
    for label in CLASSES:
        folder = tmp_path / "dataset-resized" / label
        folder.mkdir(parents=True)
        for i in range(20):
            px = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(px).save(folder / f"{label}{i}.png")
        Image.open(folder / f"{label}0.png").save(folder / f"{label}_copie.png")
    return tmp_path


def test_find_root(fake_data):
    assert find_root(fake_data).name == "dataset-resized"


def test_find_root_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_root(tmp_path)


def test_group_duplicates():
    a = np.zeros(256, dtype=bool)
    b = ~a
    ids = group_duplicates([a, b, a.copy()], threshold=10)
    assert ids[0] == ids[2] != ids[1]


def test_duplicates_stay_together(fake_data):
    df = build_split(fake_data)
    assert (df.groupby("group")["split"].nunique() == 1).all()
    copies = df[df["path"].str.contains("glass0.png|glass_copie")]
    assert copies["split"].nunique() == 1


def test_stratified(fake_data):
    df = build_split(fake_data)
    for label in CLASSES:
        assert set(df[df.label == label]["split"]) == {"train", "val", "test"}


def test_ratios():
    df = pd.DataFrame({"label": ["a"] * 100, "group": [str(i) for i in range(100)]})
    counts = assign_splits(df)["split"].value_counts()
    assert (counts["train"], counts["val"], counts["test"]) == (70, 15, 15)


def test_reproducible(fake_data):
    pd.testing.assert_frame_equal(build_split(fake_data, seed=1), build_split(fake_data, seed=1))


def test_every_image_assigned(fake_data):
    df = build_split(fake_data)
    assert len(df) == 126 and (df["split"] != "").all()
