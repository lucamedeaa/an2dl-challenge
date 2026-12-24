"""Guard the public notebooks against accidentally committed image payloads."""
import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "reproduction").glob("*.ipynb"))


class RepositoryHygieneTests(unittest.TestCase):
    def test_notebooks_have_no_embedded_image_payloads(self):
        self.assertTrue(NOTEBOOKS, "No reproduction notebooks found")
        for path in NOTEBOOKS:
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                for cell in notebook["cells"]:
                    for output in cell.get("outputs", []):
                        self.assertFalse(
                            any(mime.startswith("image/") for mime in output.get("data", {})),
                            "Image MIME output must be regenerated locally",
                        )
                    for attachment in cell.get("attachments", {}).values():
                        self.assertFalse(
                            any(mime.startswith("image/") for mime in attachment),
                            "Embedded image attachment must be reviewed before publication",
                        )

    def test_notebooks_have_no_inline_image_data_urls(self):
        self.assertTrue(NOTEBOOKS, "No reproduction notebooks found")
        for path in NOTEBOOKS:
            with self.subTest(notebook=path.name):
                self.assertIsNone(
                    re.search(r"data:image/[a-z+]+;base64,", path.read_text(encoding="utf-8"), re.I),
                    "Inline image payloads must be regenerated locally",
                )


if __name__ == "__main__":
    unittest.main()
