from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2 as cv
import numpy as np

from ocr import OpticalCharacterRecognition
from utils import Detection, read_detections_from_file, annotate_bbox

CLASSES_47 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
CLASSES_62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
CLASSES_47_MISSING = frozenset(CLASSES_62) - frozenset(CLASSES_47)


def _is_label_match(a: str, b: str, ignore_case: bool = True) -> bool:
    if ignore_case:
        if a in CLASSES_47_MISSING:
            a = a.upper()
        if b in CLASSES_47_MISSING:
            b = b.upper()
    return a == b


@dataclass
class MatchResult:
    detection: Detection | None
    ground_truth: Detection | None
    distance: float | None


@dataclass
class PrecisionRecallInfo:
    hits: list[MatchResult]
    misses: list[MatchResult]
    false_alarms: list[MatchResult]
    misclasses: list[MatchResult]

    def precision(self, cls: Optional[str] = None, eps=1e-9) -> float:
        hits = [m for m in self.hits if cls is None or _is_label_match(m.detection.label, cls)]
        false_alarms = [
            m for m in self.false_alarms if cls is None or _is_label_match(m.detection.label, cls)
        ]
        return (len(hits) + eps) / (len(hits) + len(false_alarms) + eps)

    def recall(self, cls: Optional[str] = None) -> float:
        hits = [m for m in self.hits if cls is None or _is_label_match(m.ground_truth.label, cls)]
        misses = [
            m for m in self.misses if cls is None or _is_label_match(m.ground_truth.label, cls)
        ]
        misclasses = [
            m for m in self.misclasses if cls is None or _is_label_match(m.ground_truth.label, cls)
        ]
        if len(hits) + len(misses) + len(misclasses) == 0:
            return np.nan
        return len(hits) / (len(hits) + len(misses) + len(misclasses))

    def f1(self, cls: Optional[str] = None) -> float:
        p = self.precision(cls)
        r = self.recall(cls)
        if np.isnan(p) or np.isnan(r):
            return np.nan
        if p + r == 0:
            return 0.0
        return 2 * (p * r) / (p + r)


def _detection_distance(det1: Detection, det2: Detection) -> float:
    """We want to allow rectangular or square bboxes to match, so we just use the Euclidean distance
    between centers, normalized by box size so that it is resolution-invariant.
    """
    diag1 = np.linalg.norm([det1.bbox.w, det1.bbox.h])
    diag2 = np.linalg.norm([det2.bbox.w, det2.bbox.h])
    avg_diag = (diag1 + diag2) / 2.0
    ctr_dist = np.linalg.norm(np.array(det1.bbox.center) - np.array(det2.bbox.center))
    return ctr_dist / avg_diag


def match_detections_to_ground_truth(
    detections: list[Detection], ground_truth: list[Detection], threshold: float
) -> list[MatchResult]:
    """Match detections to ground truth."""
    if not detections:
        return [MatchResult(detection=None, ground_truth=gt, distance=None) for gt in ground_truth]
    if not ground_truth:
        return [MatchResult(detection=det, ground_truth=None, distance=None) for det in detections]

    matches = []

    # distances[i, j] is the distance between detections[i] and ground_truth[j]
    pairwise_distances = np.array(
        [[_detection_distance(det, gt) for gt in ground_truth] for det in detections]
    )

    # Sort detections by global distance, so we score the globally-best detection first. This
    # is a greedy matching strategy and technically might not be the optimal matching. Good
    # enough for our purposes here, though.
    sort_i, sort_j = np.unravel_index(
        np.argsort(pairwise_distances.ravel()), pairwise_distances.shape
    )
    accounted_det, accounted_gt = set(), set()

    # Here's how this works: we loop over distances starting with the globally lowest
    # distance. If a given detection (i) or ground truth (j) has already been accounted for,
    # we skip it; each may only be scored once. Because we're iterating from lowest to
    # highest distance, we can stop as soon as we hit a distance that exceeds the threshold.
    for i, j in zip(sort_i, sort_j):
        if pairwise_distances[i, j] > threshold:
            break
        if i in accounted_det or j in accounted_gt:
            continue
        accounted_det.add(i)
        accounted_gt.add(j)

        matches.append(
            MatchResult(
                detection=detections[i],
                ground_truth=ground_truth[j],
                distance=pairwise_distances[i, j].item(),
            )
        )

    # Now add false negatives (missed ground truth)
    for j, gt in enumerate(ground_truth):
        if j in accounted_gt:
            continue
        matches.append(
            MatchResult(
                detection=None,
                ground_truth=gt,
                distance=pairwise_distances[:, j].min().item(),
            )
        )

    # Now add false positives (false alarms)
    for i, det in enumerate(detections):
        if i in accounted_det:
            continue
        matches.append(
            MatchResult(
                detection=det,
                ground_truth=None,
                distance=pairwise_distances[i, :].min().item(),
            )
        )

    return matches


def categorize_matches(matches: list[MatchResult], ignore_case: bool = True) -> PrecisionRecallInfo:
    hits = []
    misses = []
    false_alarms = []
    misclasses = []

    for m in matches:
        if m.detection is not None and m.ground_truth is not None:
            if _is_label_match(m.detection.label, m.ground_truth.label, ignore_case=ignore_case):
                hits.append(m)
            else:
                misclasses.append(m)
        elif m.detection is None and m.ground_truth is not None:
            misses.append(m)
        elif m.detection is not None and m.ground_truth is None:
            false_alarms.append(m)

    return PrecisionRecallInfo(
        hits=hits, misses=misses, false_alarms=false_alarms, misclasses=misclasses
    )


def annotate_image_with_detections(image, ocr_detections, gt_annotations, threshold, ignore_case):
    colors = {
        "correct": (0, 255, 0),
        "misclassified": (0, 255, 255),
        "missed": (0, 0, 255),
        "false alarm": (255, 0, 255),
    }

    matches = match_detections_to_ground_truth(ocr_detections, gt_annotations, threshold)
    pr_info = categorize_matches(matches, ignore_case=ignore_case)

    display = image.copy()
    for match in pr_info.hits:
        annotate_bbox(display, match.ground_truth.bbox, match.ground_truth.label, colors["correct"])
    for match in pr_info.misclasses:
        annotate_bbox(
            display,
            match.detection.bbox,
            match.ground_truth.label + "[" + match.detection.label + "]",
            colors["misclassified"],
        )
    for match in pr_info.misses:
        annotate_bbox(display, match.ground_truth.bbox, match.ground_truth.label, colors["missed"])
    for match in pr_info.false_alarms:
        annotate_bbox(display, match.detection.bbox, match.detection.label, colors["false alarm"])
    return display


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("model_checkpoint", type=Path, help="Path to model checkpoint")
    parser.add_argument("image", type=Path, help="Path to image to evaluate on")
    parser.add_argument(
        "--annotations", type=Path, help="Path to ground truth annotations (JSON)", default=None
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Distance threshold for bbox matching as a fraction of bbox size. Smaller values are"
        "more strict, meaning that bboxes must have closer centers to match.",
        default=0.75,
    )
    parser.add_argument("--confidence", default=None, type=float, help="Confidence threshold")
    parser.add_argument(
        "--case-sensitive", action="store_true", help="Whether to match case when comparing labels"
    )
    parser.add_argument(
        "--visualize", action="store_true", help="Whether to display the annotated image"
    )
    args = parser.parse_args()

    assert 0.0 < args.threshold < 1.0, "Distance threshold must be between 0 and 1"
    assert (
        args.confidence is None or 0.0 < args.confidence < 1.0
    ), "Confidence threshold must be between 0 and 1"

    if args.annotations is None:
        args.annotations = args.image.with_suffix(".json")

    gt_annotations = read_detections_from_file(args.annotations)
    kwargs = {}
    if args.confidence is not None:
        kwargs["confidence_threshold"] = args.confidence
    ocr = OpticalCharacterRecognition.new_from_checkpoint(args.model_checkpoint, **kwargs)
    image = cv.imread(str(args.image))
    ocr_detections = ocr.process_image(image)

    matches = match_detections_to_ground_truth(
        ocr_detections, gt_annotations, threshold=args.threshold
    )
    pr_info = categorize_matches(matches, ignore_case=not args.case_sensitive)
    print(f"Precision: {pr_info.precision():.4f}")
    print(f"Recall: {pr_info.recall():.4f}")
    print(f"F1 Score: {pr_info.f1():.4f}")

    if args.visualize:
        display = annotate_image_with_detections(
            image,
            ocr_detections,
            gt_annotations,
            args.threshold,
            ignore_case=not args.case_sensitive,
        )
        cv.imshow("Evaluation", display)
        cv.waitKey(0)
        cv.destroyAllWindows()
