import unittest

from __init__ import BaseNotebookTest


class NotebookTests(BaseNotebookTest):
    def test_mcqmc_2020_qmc_software_tutorial_notebook(self):
        self.run_notebook(
            "../../demos/talk_paper_demos/MCQMC_Tutorial_2020/MCQMC_2020_QMC_Software_Tutorial.ipynb"
        )


if __name__ == "__main__":
    unittest.main()
