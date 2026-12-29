import cv2 as cv
import numpy as np
import pytest
import torch

from early_stopping import EarlyStopper
from evaluate import (
    MatchResult,
    PrecisionRecallInfo,
    _is_label_match,
    categorize_matches,
    match_detections_to_ground_truth,
)
from models import (
    CannotParseModelName,
    EMNISTConvNet,
    EMNISTLogisticRegression,
    EMNISTMultiLayerPerceptron,
    EMNISTResConvNet,
    get_model,
)
from ocr import CharacterSegmenter, OpticalCharacterRecognition
from utils import (
    BBox,
    Detection,
    Patch,
    crop_to_bbox,
    numpy_to_torch,
    read_detections_from_file,
    torch_to_numpy,
    write_detections_to_file,
)


def test_bbox_center_and_xyxy():
    bbox = BBox(x=10, y=20, w=30, h=40)
    assert bbox.center == (25.0, 40.0)
    assert bbox.xyxy == (10, 20, 40, 60)


def test_bbox_iou():
    box_a = BBox(0, 0, 10, 10)
    box_disjoint = BBox(20, 20, 10, 10)
    box_touching = BBox(10, 0, 10, 10)
    box_partial = BBox(5, 0, 10, 10)
    box_zero = BBox(0, 0, 0, 0)

    assert box_a.iou(box_a) == pytest.approx(1.0)
    assert box_a.iou(box_disjoint) == pytest.approx(0.0)
    assert box_a.iou(box_touching) == pytest.approx(0.0)
    assert box_a.iou(box_partial) == pytest.approx(50.0 / 150.0)
    assert box_a.iou(box_zero) == pytest.approx(0.0)
    assert box_zero.iou(box_zero) == pytest.approx(0.0)


def test_numpy_to_torch_single_arrays():
    arr_2d = np.arange(12, dtype=np.float32).reshape(3, 4)
    t_2d = numpy_to_torch(arr_2d)
    assert t_2d.shape == (1, 1, 3, 4)
    assert torch.equal(t_2d[0, 0], torch.from_numpy(arr_2d))

    arr_3d = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    t_3d = numpy_to_torch(arr_3d)
    assert t_3d.shape == (1, 3, 2, 4)
    assert t_3d.dtype == torch.uint8

    arr_4d = np.zeros((5, 28, 28, 1), dtype=np.float32)
    t_4d = numpy_to_torch(arr_4d)
    assert t_4d.shape == (5, 1, 28, 28)

    with pytest.raises(ValueError):
        numpy_to_torch(np.zeros((4,), dtype=np.float32))
    with pytest.raises(TypeError):
        numpy_to_torch("invalid")  # type: ignore[arg-type]


def test_numpy_to_torch_list_of_arrays():
    list_2d = [np.ones((28, 28), dtype=np.float32), np.zeros((28, 28), dtype=np.float32)]
    t_from_2d = numpy_to_torch(list_2d)
    assert t_from_2d.shape == (2, 1, 28, 28)
    assert float(t_from_2d[0].sum()) == pytest.approx(28 * 28)
    assert float(t_from_2d[1].sum()) == pytest.approx(0.0)

    list_3d = [np.zeros((16, 20, 3), dtype=np.uint8) for _ in range(3)]
    t_from_3d = numpy_to_torch(list_3d)
    assert t_from_3d.shape == (3, 3, 16, 20)


def test_torch_to_numpy_and_roundtrip():
    t_3d = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    out_3d = torch_to_numpy(t_3d)
    assert len(out_3d) == 1
    assert out_3d[0].shape == (3, 4, 2)

    t_4d = torch.arange(3 * 1 * 5 * 6, dtype=torch.float32).reshape(3, 1, 5, 6)
    out_4d = torch_to_numpy(t_4d)
    assert len(out_4d) == 3
    assert all(arr.shape == (5, 6, 1) for arr in out_4d)

    roundtrip = numpy_to_torch(out_4d)
    assert torch.equal(roundtrip, t_4d)


def test_crop_to_bbox():
    img = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(10, 10, 3)
    bbox = BBox(x=2, y=3, w=4, h=5)
    cropped = crop_to_bbox(img, bbox)
    assert cropped.shape == (5, 4, 3)
    assert np.array_equal(cropped, img[3:8, 2:6])


def test_detections_json_roundtrip(tmp_path):
    detections = [
        Detection(bbox=BBox(10, 20, 30, 40), label="A"),
        Detection(bbox=BBox(50, 60, 15, 25), label="7"),
    ]
    json_path = tmp_path / "detections.json"
    write_detections_to_file(detections, json_path)
    loaded = read_detections_from_file(json_path)
    assert loaded == detections

    txt_path = tmp_path / "detections.txt"
    with pytest.raises(AssertionError):
        write_detections_to_file(detections, txt_path)
    with pytest.raises(AssertionError):
        read_detections_from_file(txt_path)


def test_early_stopper_min_mode():
    stopper = EarlyStopper(patience=3, mode="min")
    assert stopper.update(1.0) is False
    assert stopper.counter == 0
    assert stopper.update(1.2) is False
    assert stopper.counter == 1
    assert stopper.update(0.8) is False  # improves, resets counter
    assert stopper.counter == 0
    assert stopper.best_value == pytest.approx(0.8)
    assert stopper.update(0.8) is False  # equal does not improve
    assert stopper.counter == 1
    assert stopper.update(0.9) is False
    assert stopper.counter == 2
    assert stopper.update(1.0) is True  # hits patience == 3


def test_early_stopper_max_mode():
    stopper = EarlyStopper(patience=2, mode="max")
    assert stopper.update(0.5) is False
    assert stopper.best_value == pytest.approx(0.5)
    assert stopper.update(0.4) is False
    assert stopper.counter == 1
    assert stopper.update(0.7) is False  # improves, resets counter
    assert stopper.counter == 0
    assert stopper.update(0.6) is False
    assert stopper.update(0.6) is True


def test_early_stopper_invalid_mode():
    with pytest.raises(ValueError):
        EarlyStopper(patience=2, mode="avg")


def test_early_stopper_state_dict_roundtrip():
    stopper = EarlyStopper(patience=3, mode="max")
    stopper.update(0.5)
    stopper.update(0.4)
    state = stopper.state_dict()

    restored = EarlyStopper(patience=1, mode="min").load_state_dict(state)
    assert restored.mode == "max"
    assert restored.patience == 3
    assert restored.best_value == pytest.approx(0.5)
    assert restored.counter == 1
    assert restored.update(0.4) is False
    assert restored.update(0.4) is True


@pytest.mark.parametrize(
    ("slug", "expected_cls"),
    [
        ("logreg", EMNISTLogisticRegression),
        ("mlp_128_3", EMNISTMultiLayerPerceptron),
        ("mlp_0_1", EMNISTMultiLayerPerceptron),
        ("cnn_16_2_64_2", EMNISTConvNet),
        ("cnn_16_2_64_1", EMNISTConvNet),
        ("rescnn_48_25", EMNISTResConvNet),
    ],
)
def test_get_model_valid_slugs_and_forward_shapes(slug, expected_cls):
    model = get_model(slug, num_classes=47)
    assert isinstance(model, expected_cls)
    x = torch.randn(4, 1, 28, 28)
    out = model(x)
    assert out.shape == (4, 47)


@pytest.mark.parametrize(
    "bad_slug", ["resnet", "mlp_128", "cnn_16_2", "rescnn_48", "logreg_extra", ""]
)
def test_get_model_invalid_slugs_raise(bad_slug):
    with pytest.raises(CannotParseModelName):
        get_model(bad_slug, num_classes=47)


def test_is_label_match_case_insensitive_merged_vs_distinct():
    # Merged classes (not in CLASSES_47 lowercase) should match across case
    for lower, upper in [("c", "C"), ("z", "Z"), ("o", "O"), ("s", "S"), ("x", "X")]:
        assert _is_label_match(lower, upper, ignore_case=True) is True
        assert _is_label_match(upper, lower, ignore_case=True) is True

    # Distinct 47-class lowercase letters must remain distinct from uppercase
    for lower, upper in [("a", "A"), ("b", "B"), ("d", "D"), ("q", "Q"), ("r", "R")]:
        assert _is_label_match(lower, upper, ignore_case=True) is False
        assert _is_label_match(upper, lower, ignore_case=True) is False
        assert _is_label_match(lower, lower, ignore_case=True) is True


def test_is_label_match_case_sensitive():
    assert _is_label_match("c", "C", ignore_case=False) is False
    assert _is_label_match("z", "Z", ignore_case=False) is False
    assert _is_label_match("c", "c", ignore_case=False) is True


def test_match_detections_to_ground_truth():
    gt = [Detection(BBox(10, 10, 20, 20), "A"), Detection(BBox(100, 100, 20, 20), "B")]
    det_exact = [Detection(BBox(10, 10, 20, 20), "A"), Detection(BBox(100, 100, 20, 20), "B")]
    exact_matches = match_detections_to_ground_truth(det_exact, gt, threshold=0.5)
    assert len(exact_matches) == 2
    assert all(m.detection is not None and m.ground_truth is not None for m in exact_matches)
    assert all(m.distance == pytest.approx(0.0) for m in exact_matches)

    # Threshold rejection produces 1 miss + 1 false alarm
    det_far = [Detection(BBox(200, 200, 20, 20), "A")]
    far_matches = match_detections_to_ground_truth(det_far, [gt[0]], threshold=0.5)
    assert len(far_matches) == 2
    misses = [m for m in far_matches if m.detection is None]
    false_alarms = [m for m in far_matches if m.ground_truth is None]
    assert len(misses) == 1 and misses[0].ground_truth == gt[0]
    assert len(false_alarms) == 1 and false_alarms[0].detection == det_far[0]

    # Empty detections
    empty_det_matches = match_detections_to_ground_truth([], gt, threshold=0.75)
    assert empty_det_matches == [
        MatchResult(detection=None, ground_truth=g, distance=None) for g in gt
    ]

    # Empty ground truth
    empty_gt_matches = match_detections_to_ground_truth(det_exact, [], threshold=0.75)
    assert empty_gt_matches == [
        MatchResult(detection=d, ground_truth=None, distance=None) for d in det_exact
    ]

    # Both empty
    assert match_detections_to_ground_truth([], [], threshold=0.75) == []


def test_categorize_matches_and_precision_recall_f1():
    gt_a = Detection(BBox(0, 0, 10, 10), "A")
    gt_b = Detection(BBox(20, 0, 10, 10), "B")
    gt_c = Detection(BBox(40, 0, 10, 10), "C")
    det_a = Detection(BBox(0, 0, 10, 10), "A")  # hit
    det_b_wrong = Detection(BBox(20, 0, 10, 10), "D")  # misclass
    det_extra = Detection(BBox(80, 0, 10, 10), "E")  # false alarm

    matches = [
        MatchResult(detection=det_a, ground_truth=gt_a, distance=0.0),
        MatchResult(detection=det_b_wrong, ground_truth=gt_b, distance=0.0),
        MatchResult(detection=None, ground_truth=gt_c, distance=None),  # miss
        MatchResult(detection=det_extra, ground_truth=None, distance=None),
    ]
    pr = categorize_matches(matches, ignore_case=True)
    assert len(pr.hits) == 1
    assert len(pr.misclasses) == 1
    assert len(pr.misses) == 1
    assert len(pr.false_alarms) == 1

    # Precision = 1 / (1 + 1) = 0.5; Recall = 1 / (1 + 1 + 1) = 1/3
    assert pr.precision() == pytest.approx(0.5)
    assert pr.recall() == pytest.approx(1.0 / 3.0)
    assert pr.f1() == pytest.approx(2 * 0.5 * (1.0 / 3.0) / (0.5 + 1.0 / 3.0))

    # Absent class -> recall and f1 are NaN
    assert np.isnan(pr.recall("Z"))
    assert np.isnan(pr.f1("Z"))

    # Zero precision + zero recall -> f1 == 0.0 (avoid ZeroDivisionError)
    all_wrong = PrecisionRecallInfo(
        hits=[],
        misses=[MatchResult(detection=None, ground_truth=gt_a, distance=None)],
        false_alarms=[MatchResult(detection=det_extra, ground_truth=None, distance=None)],
        misclasses=[],
    )
    assert all_wrong.precision() == pytest.approx(0.0, abs=1e-6)
    assert all_wrong.recall() == pytest.approx(0.0)
    assert all_wrong.f1() == pytest.approx(0.0, abs=1e-6)


def _render_text_image(
    text: str,
    size: tuple[int, int],
    bg_color: tuple[int, int, int],
    ink_color: tuple[int, int, int],
    font_scale: float,
    thickness: int,
) -> np.ndarray:
    h, w = size
    img = np.full((h, w, 3), bg_color, dtype=np.uint8)
    origin = (max(10, w // 10), int(h * 0.7))
    cv.putText(img, text, origin, cv.FONT_HERSHEY_SIMPLEX, font_scale, ink_color, thickness)
    return img


def _assert_valid_segmenter_patches(patches: list[Patch], img_shape: tuple[int, ...]) -> None:
    h, w = img_shape[:2]
    assert len(patches) > 0
    for patch in patches:
        assert isinstance(patch, Patch)
        assert patch.pixels.shape == (28, 28)
        assert patch.pixels.dtype == np.float32
        pmin = float(patch.pixels.min())
        pmax = float(patch.pixels.max())
        assert 0.0 <= pmin <= pmax <= 1.0
        assert pmax > 0.5
        corners = [
            patch.pixels[0, 0],
            patch.pixels[0, -1],
            patch.pixels[-1, 0],
            patch.pixels[-1, -1],
        ]
        assert all(float(c) < 0.1 for c in corners)
        assert patch.bbox.w > 0 and patch.bbox.h > 0
        assert 0 <= patch.bbox.x and patch.bbox.x + patch.bbox.w <= w
        assert 0 <= patch.bbox.y and patch.bbox.y + patch.bbox.h <= h


def test_segmenter_blank_images():
    segmenter = CharacterSegmenter()
    blank_white = np.full((120, 240, 3), 255, dtype=np.uint8)
    blank_black = np.zeros((120, 240, 3), dtype=np.uint8)
    assert segmenter(blank_white) == []
    assert segmenter(blank_black) == []


def test_segmenter_dark_on_light():
    segmenter = CharacterSegmenter()
    img = _render_text_image(
        "A B C",
        size=(160, 360),
        bg_color=(255, 255, 255),
        ink_color=(0, 0, 0),
        font_scale=2.2,
        thickness=4,
    )
    patches = segmenter(img)
    _assert_valid_segmenter_patches(patches, img.shape)
    assert len(patches) == 3


def test_segmenter_light_on_dark():
    segmenter = CharacterSegmenter()
    img = _render_text_image(
        "A B C",
        size=(160, 360),
        bg_color=(0, 0, 0),
        ink_color=(255, 255, 255),
        font_scale=2.2,
        thickness=4,
    )
    patches = segmenter(img)
    _assert_valid_segmenter_patches(patches, img.shape)
    assert len(patches) == 3


def test_segmenter_green_ink_on_white():
    segmenter = CharacterSegmenter()
    img = _render_text_image(
        "A B C",
        size=(160, 360),
        bg_color=(255, 255, 255),
        ink_color=(0, 180, 0),
        font_scale=2.2,
        thickness=4,
    )
    patches = segmenter(img)
    _assert_valid_segmenter_patches(patches, img.shape)
    assert len(patches) == 3


def test_segmenter_low_and_high_resolution():
    segmenter = CharacterSegmenter()
    low_res = _render_text_image(
        "A B C",
        size=(100, 240),
        bg_color=(255, 255, 255),
        ink_color=(0, 0, 0),
        font_scale=1.3,
        thickness=2,
    )
    high_res = _render_text_image(
        "A B C",
        size=(400, 960),
        bg_color=(255, 255, 255),
        ink_color=(0, 0, 0),
        font_scale=5.2,
        thickness=8,
    )
    low_patches = segmenter(low_res)
    high_patches = segmenter(high_res)
    _assert_valid_segmenter_patches(low_patches, low_res.shape)
    _assert_valid_segmenter_patches(high_patches, high_res.shape)
    assert len(low_patches) == 3
    assert len(high_patches) == 3


def test_ocr_blank_and_annotate():
    labels = [str(i) for i in range(47)]
    ocr = OpticalCharacterRecognition(
        segmenter=CharacterSegmenter(),
        classifier=get_model("logreg", num_classes=47),
        class_labels=labels,
        confidence_threshold=0.0,
    )
    blank = np.full((120, 240, 3), 255, dtype=np.uint8)
    assert ocr.process_image(blank) == []

    img = _render_text_image(
        "A B",
        size=(160, 320),
        bg_color=(255, 255, 255),
        ink_color=(0, 0, 0),
        font_scale=2.2,
        thickness=4,
    )
    dets = ocr.process_image(img)
    assert len(dets) == 2
    annotated = ocr.annotate(img)
    assert annotated.shape == img.shape
    assert annotated.dtype == np.uint8
