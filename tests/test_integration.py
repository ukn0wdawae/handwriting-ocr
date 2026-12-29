from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np
import pytest
import torch

from evaluate import categorize_matches, match_detections_to_ground_truth
from ocr import OpticalCharacterRecognition
from utils import read_detections_from_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoint_best.pt"
ANSWERKEY_CHECKPOINT = PROJECT_ROOT / "answerkey" / "checkpoint_best.pt"

DATASET_CASES = [
    ("quick_brown_fox.jpg", 0.90),
    ("chalkboard.png", 0.90),
    ("alphabet.jpg", 0.90),
    ("pi.jpg", 0.80),
    ("crazy_frederick.jpg", 0.80),
    ("five_boxing_wizards.jpg", 0.90),
]


def _get_checkpoint_path() -> Path:
    if MODEL_CHECKPOINT.exists():
        return MODEL_CHECKPOINT
    if ANSWERKEY_CHECKPOINT.exists():
        return ANSWERKEY_CHECKPOINT
    raise FileNotFoundError("No checkpoint found in models/ or answerkey/")


@pytest.fixture(scope="module")
def ocr_system() -> OpticalCharacterRecognition:
    return OpticalCharacterRecognition.new_from_checkpoint(_get_checkpoint_path())


def _evaluate_image(
    ocr_system: OpticalCharacterRecognition,
    image: np.ndarray,
    gt_path: Path,
    threshold: float = 0.75,
) -> tuple[float, float, float]:
    gt_annotations = read_detections_from_file(gt_path)
    detections = ocr_system.process_image(image)
    matches = match_detections_to_ground_truth(detections, gt_annotations, threshold=threshold)
    pr_info = categorize_matches(matches, ignore_case=True)
    return pr_info.precision(), pr_info.recall(), pr_info.f1()


def _make_green_on_white(image: np.ndarray) -> np.ndarray:
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv.GaussianBlur(gray, (0, 0), 35)
    diff = np.clip(bg - gray, 0.0, None)
    alpha = np.clip(diff / (max(float(diff.max()), 1.0) * 0.45), 0.0, 1.0)[..., None]
    white = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    green = np.array([0.0, 180.0, 0.0], dtype=np.float32)
    return np.clip((1.0 - alpha) * white + alpha * green, 0, 255).astype(np.uint8)


@pytest.mark.parametrize(("filename", "min_f1"), DATASET_CASES)
def test_ocr_dataset_image(ocr_system: OpticalCharacterRecognition, filename: str, min_f1: float):
    image_path = DATA_DIR / filename
    gt_path = image_path.with_suffix(".json")
    image = cv.imread(str(image_path))
    assert image is not None, f"Failed to load {image_path}"

    precision, recall, f1 = _evaluate_image(ocr_system, image, gt_path)
    assert (
        f1 >= min_f1
    ), f"{filename}: F1={f1:.4f} (P={precision:.4f}, R={recall:.4f}) below {min_f1:.2f}"


def test_ocr_overall_dataset_f1(ocr_system: OpticalCharacterRecognition):
    all_matches = []
    for filename, _ in DATASET_CASES:
        image_path = DATA_DIR / filename
        gt_path = image_path.with_suffix(".json")
        image = cv.imread(str(image_path))
        assert image is not None, f"Failed to load {image_path}"
        gt_annotations = read_detections_from_file(gt_path)
        detections = ocr_system.process_image(image)
        all_matches.extend(
            match_detections_to_ground_truth(detections, gt_annotations, threshold=0.75)
        )

    pr_info = categorize_matches(all_matches, ignore_case=True)
    overall_f1 = pr_info.f1()
    assert overall_f1 >= 0.90, (
        f"Overall F1={overall_f1:.4f} "
        f"(P={pr_info.precision():.4f}, R={pr_info.recall():.4f}) below 0.90"
    )


def test_ocr_synthetic_green_ink_and_inverted(ocr_system: OpticalCharacterRecognition):
    image_path = DATA_DIR / "quick_brown_fox.jpg"
    gt_path = image_path.with_suffix(".json")
    image = cv.imread(str(image_path))
    assert image is not None

    green_img = _make_green_on_white(image)
    p_green, r_green, f1_green = _evaluate_image(ocr_system, green_img, gt_path)
    assert (
        f1_green >= 0.85
    ), f"Green-ink variant: F1={f1_green:.4f} (P={p_green:.4f}, R={r_green:.4f}) below 0.85"

    inverted_img = 255 - image
    p_inv, r_inv, f1_inv = _evaluate_image(ocr_system, inverted_img, gt_path)
    assert (
        f1_inv >= 0.85
    ), f"Color-inverted variant: F1={f1_inv:.4f} (P={p_inv:.4f}, R={r_inv:.4f}) below 0.85"


@pytest.mark.parametrize("ckpt_name", ["logreg_best.pt", "mlp_best.pt", "checkpoint_best.pt"])
def test_trained_checkpoints_metadata_and_loading(ckpt_name: str):
    ckpt_path = PROJECT_ROOT / "models" / ckpt_name
    assert ckpt_path.exists(), f"Expected trained model file {ckpt_path} to exist"
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    expected_keys = {
        "epoch",
        "name",
        "history",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "stopper_state_dict",
        "classes",
        "model_slug",
    }
    assert expected_keys.issubset(raw.keys())
    assert len(raw["classes"]) == 47
    ocr = OpticalCharacterRecognition.new_from_checkpoint(ckpt_path)
    assert len(ocr.class_labels) == 47


def test_evaluate_cli_runs_without_confidence_flag():
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "src" / "evaluate.py"),
            str(_get_checkpoint_path()),
            str(DATA_DIR / "quick_brown_fox.jpg"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Precision:" in result.stdout
    assert "Recall:" in result.stdout
    assert "F1 Score:" in result.stdout
