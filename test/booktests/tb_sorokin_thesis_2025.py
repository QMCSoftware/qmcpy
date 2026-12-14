import unittest
from testbook import testbook
from __init__ import TB_TIMEOUT, BaseNotebookTest


class NotebookTests(BaseNotebookTest):

    def test_sorokin_thesis_2025_notebook(self):
        path = self._notebook_test_path(
            "../../demos/talk_paper_demos/SorokinThesis2025/sorokin_thesis_2025.ipynb"
        )
        with testbook(path, execute=True, timeout=TB_TIMEOUT) as tb:
            # On the demo data, each L1 ratio gives a distinct coefficient vector.
            # Each penalty choice should produce a distinct coefficient vector.
            n_fits = tb.value(
                "results.filter(like='Elastic-Net', axis=0)"
                ".loc[:, 'Age':'Intercept'].drop_duplicates().shape[0]"
            )
            self.assertEqual(n_fits, 3)


if __name__ == "__main__":
    unittest.main()
