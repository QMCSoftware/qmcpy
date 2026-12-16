import shutil
import tempfile
import unittest
from pathlib import Path

from __init__ import BaseNotebookTest, pip_install


class NotebookTests(BaseNotebookTest):

    def setUp(self):
        super().setUp()
        pip_install("sympy", "matplotlib", "scipy")

    def test_argonne_talk_2023_figures_notebook(self):
        notebook_path, notebook_dir = self.locate_notebook(
            "../../demos/talk_paper_demos/Argonne_Talk_2023_May/Argonne_2023_Talk_Figures.ipynb"
        )
        with tempfile.TemporaryDirectory() as tmp:
            test_path = Path(tmp) / Path(notebook_path).name
            for name in (test_path.name, "iid_ld.npz", "ld_parallel.npz"):
                shutil.copy2(Path(notebook_dir) / name, Path(tmp) / name)
            self.run_notebook(
                test_path,
                # Cover both decompositions through four time steps for CI.
                replacements={"m_steps = 7": "m_steps = 3"},
                stop_at_pattern="qp.util.stop_notebook()",
            )
            self.assertTrue((Path(tmp) / "optionpricing.eps").is_file())


if __name__ == "__main__":
    unittest.main()
