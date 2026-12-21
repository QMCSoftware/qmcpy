import unittest
from pathlib import Path

from __init__ import BaseNotebookTest


class NotebookTests(BaseNotebookTest):

    def test_mixed_distributions_notebook(self):
        path = Path(__file__).resolve().parents[2] / "demos/mixed_distributions.ipynb"
        # Run both integrands on the first five seeded mixtures at every sample size.
        original = "n_cases100 = 100"
        self.assertEqual(path.read_text(encoding="utf-8").count(original), 1)
        self.run_notebook(path, replacements={original: "n_cases100 = 5"})


if __name__ == "__main__":
    unittest.main()
