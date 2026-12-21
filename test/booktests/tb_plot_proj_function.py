import unittest
from pathlib import Path

from __init__ import BaseNotebookTest

NOTEBOOK = Path(__file__).resolve().parents[2] / "demos" / "plot_proj_function.ipynb"


class NotebookTests(BaseNotebookTest):

    def test_plot_proj_function_notebook(self):
        # Use the bundled vector and render every projection on a smaller canvas.
        vector = "kuo.lattice-33002-1024-1048576.9125.txt"
        url = f"https://raw.githubusercontent.com/QMCSoftware/LDData/refs/heads/main/lattice/{vector}"
        grid = "d_horizontal = range(d)"
        replacements = {url: vector, grid: f"figfac=2, {grid}"}
        source = NOTEBOOK.read_text(encoding="utf-8")
        for key in replacements:
            self.assertIn(key, source)
        self.run_notebook(NOTEBOOK, replacements)


if __name__ == "__main__":
    unittest.main()
