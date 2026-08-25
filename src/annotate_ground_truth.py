import string
from pathlib import Path

import cv2 as cv
import numpy as np

from utils import BBox, Detection, read_detections_from_file, write_detections_to_file


class Annotator:
    def __init__(self, image: np.ndarray, annotations_file: Path):
        if annotations_file.exists():
            self.detections = read_detections_from_file(annotations_file)
        else:
            self.detections = []
        self.file = annotations_file
        self.image = image
        self.selected = None
        self.window_name = "Annotation Tool"

        self.drag_new = None
        cv.namedWindow(self.window_name)
        cv.setMouseCallback(self.window_name, self._mouse_callback)

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONUP:
            if len(self.detections) > 0:
                click_point = np.array([x, y])
                bbox_centers = np.array([det.bbox.center for det in self.detections])
                distances = np.linalg.norm(bbox_centers - click_point, axis=1)
                closest_idx = np.argmin(distances)
                if distances[closest_idx] < 20:  # Threshold for selection
                    self.selected = self.detections[closest_idx]
                else:
                    self.selected = None
        elif event == cv.EVENT_RBUTTONDOWN:
            self.selected = Detection(BBox(x, y, 0, 0), "")
            self.detections.append(self.selected)
            self.drag_new = (x, y)
        elif event == cv.EVENT_RBUTTONUP:
            self.drag_new = None
        elif event == cv.EVENT_MOUSEMOVE and self.drag_new is not None:
            x1 = min(self.drag_new[0], x)
            y1 = min(self.drag_new[1], y)
            x2 = max(self.drag_new[0], x)
            y2 = max(self.drag_new[1], y)
            self.selected.bbox = BBox(x1, y1, x2 - x1, y2 - y1)
            self.draw_state()

    def draw_state(self):
        display = self.image.copy()
        for det in self.detections:
            color = (0, 255, 0) if det == self.selected else (255, 0, 0)
            x1, y1, x2, y2 = det.bbox.xyxy
            cv.rectangle(display, (x1, y1), (x2, y2), color, 2)
            if det.label:
                cv.putText(
                    display,
                    det.label,
                    (det.bbox.x, det.bbox.y - 10),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                )
        cv.imshow(self.window_name, display)

    def get_user_annotations(self, print_instructions: bool = True) -> list[Detection]:
        if print_instructions:
            print("Instructions:")
            print(" - Green bounding box is 'selected'")
            print(" - Left Click: Select bounding box center")
            print(" - Right Click + Drag: Create new bounding box")
            print(" - TAB: Cycle through bounding boxes")
            print(" - DEL/BACKSPACE: Delete selected bounding box")
            print(" - Type alphanumeric characters to label selected bounding box")
            print(" - ESC: Finish annotation and save to file")
        while True:
            self.draw_state()
            key = cv.waitKey(1) & 0xFF
            if key == 27:
                # ESC
                break
            elif key in [40, 127] and self.selected is not None:
                # DEL or BACKSPACE
                idx = self.detections.index(self.selected)
                self.detections.remove(self.selected)
                if self.detections:
                    self.selected = self.detections[idx % len(self.detections)]
                else:
                    self.selected = None
            elif key == 9:
                # TAB
                if self.selected is not None:
                    idx = self.detections.index(self.selected)
                    self.selected = self.detections[(idx + 1) % len(self.detections)]
                elif self.detections:
                    self.selected = self.detections[0]
            else:
                label = chr(key)
                if label in string.digits + string.ascii_letters:
                    if self.selected is not None:
                        self.selected.label = label
        cv.destroyAllWindows()
        return self.detections


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Annotate ground truth for OCR.")
    parser.add_argument("image_path", type=Path, help="Path to the image file.")
    parser.add_argument("annotations_file", type=Path, help="Path to the annotations file.")
    args = parser.parse_args()

    image = cv.imread(str(args.image_path))
    annotator = Annotator(image, args.annotations_file)
    annotations = annotator.get_user_annotations()
    write_detections_to_file(annotations, args.annotations_file)
