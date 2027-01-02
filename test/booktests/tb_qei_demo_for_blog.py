import unittest
from pathlib import Path

from __init__ import BaseNotebookTest


class NotebookTests(BaseNotebookTest):

    def test_qei_demo_for_blog_notebook(self):

        notebook_path = Path(__file__).resolve().parents[2] / "demos/qei-demo-for-blog.ipynb"
        # Keep IID, lattice and Sobol estimates and their quartiles at every tested size.
        replacements = {
            "2 ** np.arange(4, 20)": "2 ** np.arange(4, 13)",
            "num_repeats = 50": "num_repeats = 4",
            "abs_tol=5e-7)": "abs_tol=1e-1)",
            "[2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]": "[1e-1]",
            "[5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]": "[1e-1]",
            "trials = 25": "trials = 1",
        }
        source = notebook_path.read_text(encoding="utf-8")
        for key in replacements:
            self.assertIn(key, source)
        self.run_notebook(notebook_path, replacements)


if __name__ == "__main__":
    unittest.main()
