"""Checks for the browser-based MRI annotation page."""

from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class MriBrowserTests(unittest.TestCase):
    def test_mri_page_contains_main_annotation_controls(self) -> None:
        page = (PROJECT_ROOT / "docs" / "mri_annotator.html").read_text(
            encoding="utf-8"
        )
        for element_id in (
            'id="mri-file"',
            'id="slice-slider"',
            'id="mri-canvas"',
            'id="undo-stroke"',
            'id="export-mask"',
        ):
            self.assertIn(element_id, page)

    def test_mri_runtime_files_are_present(self) -> None:
        required_files = (
            PROJECT_ROOT / "docs" / "assets" / "mri_annotator.js",
            PROJECT_ROOT / "docs" / "assets" / "mri_annotator.css",
            PROJECT_ROOT / "docs" / "assets" / "runtime" / "nifti-reader-min.js",
            PROJECT_ROOT / "docs" / "assets" / "runtime" / "NIFTI_READER_LICENSE.txt",
        )
        for path in required_files:
            self.assertTrue(path.is_file(), path)

    def test_prediction_page_links_to_mri_annotation(self) -> None:
        page = (PROJECT_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn('href="mri_annotator.html"', page)


if __name__ == "__main__":
    unittest.main()
