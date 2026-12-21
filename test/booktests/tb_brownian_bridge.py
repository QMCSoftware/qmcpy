import unittest
from pathlib import Path

from __init__ import BaseNotebookTest

NOTEBOOK = Path(__file__).resolve().parents[2] / "demos" / "brownian_bridge.ipynb"


class NotebookTests(BaseNotebookTest):

    def test_brownian_bridge_notebook(self):
        # Shorten only the timing sweep. Exercise all three decompositions and the Asian option.
        dims = "dims = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]"
        self.assertIn(dims, NOTEBOOK.read_text(encoding="utf-8"))
        self.run_notebook(NOTEBOOK, {dims: "dims = [4, 8, 16, 32, 64, 128, 256]"})


if __name__ == "__main__":
    unittest.main()
