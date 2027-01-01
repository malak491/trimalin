import pytest
from PIL import Image

from src.vision.model import build_model
from src.vision.predict import check_folder, choose_threshold, load_image, top3


def test_wrong_format_is_refused(tmp_path):
    (tmp_path / "a.gif").write_bytes(b"x")
    with pytest.raises(ValueError, match="JPG ou PNG"):
        load_image(tmp_path / "a.gif")


def test_too_big_file_is_refused(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"0" * (10 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="10 Mo"):
        load_image(tmp_path / "a.jpg")


def test_broken_image_is_refused(tmp_path):
    (tmp_path / "a.png").write_bytes(b"pas une image")
    with pytest.raises(ValueError, match="illisible"):
        load_image(tmp_path / "a.png")


def test_top3_is_sorted():
    result = top3(build_model("resnet18", pretrained=False).eval(), Image.new("RGB", (300, 200)))
    assert len(result) == 3 and result[0][1] >= result[1][1] >= result[2][1]


def test_threshold_ignores_wrong_answers():
    assert choose_threshold([0.9, 0.8, 0.1], [True, True, False]) == pytest.approx(0.805)


def test_check_folder_flags_low_scores(tmp_path, monkeypatch):
    Image.new("RGB", (50, 50)).save(tmp_path / "a.jpg")
    monkeypatch.setattr("src.vision.predict.load_model", lambda *a: build_model("resnet18", pretrained=False).eval())
    assert check_folder(tmp_path, "w.pt", threshold=1.1).signalee.tolist() == [True]
