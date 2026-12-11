import unittest
from pathlib import Path

from vericlaim.agents.image_agent import CLASS_NAMES, VEHIDE_ROOT, _polygon_to_yolo, _select_sources


class YoloAnnotationConversionTests(unittest.TestCase):
    def test_polygon_becomes_normalized_yolo_detection_box(self):
        region = {"class": "rach", "all_x": [10, 30, 20], "all_y": [5, 15, 25]}
        label = _polygon_to_yolo(region, width=100, height=50)
        self.assertEqual(label, "3 0.200000 0.300000 0.200000 0.400000")

    def test_unknown_class_is_skipped(self):
        region = {"class": "unknown", "all_x": [1, 4], "all_y": [1, 4]}
        self.assertIsNone(_polygon_to_yolo(region, width=10, height=10))

    def test_original_dataset_classes_are_preserved(self):
        self.assertEqual(len(CLASS_NAMES), 7)

    def test_limit_selects_first_n_images_in_stable_order(self):
        folder = VEHIDE_ROOT / "validation" / "validation"
        selected = _select_sources(folder, limit=2)
        expected = sorted(
            (path for path in folder.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}),
            key=lambda path: path.as_posix().casefold(),
        )[:2]
        self.assertEqual([Path(path) for path in selected], expected)


if __name__ == "__main__":
    unittest.main()
