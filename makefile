# Prefer an active environment, then the repository's conventional qmcpy Conda
# environment, before falling back to a system interpreter. Override with
# ``make PYTHON=/path/to/python <target>`` when needed.
PYTHON ?= $(shell command -v python 2>/dev/null || { [ -n "$$CONDA_PREFIX" ] && command -v "$$CONDA_PREFIX/bin/python" 2>/dev/null; } || { command -v conda >/dev/null 2>&1 && conda run -n qmcpy python -c 'import sys; print(sys.executable)' 2>/dev/null; } || command -v python3 2>/dev/null)
# Emit pytest-xdist argument if available; can be overridden on the make command line
PYTEST_XDIST ?= $(shell $(PYTHON) scripts/pytest_xdist.py 2>/dev/null)
PYTEST ?=
SMOKE_CODE_CELLS ?= 2
WITH_MPMC ?= 0
HAS_MPMC ?= $(shell $(PYTHON) -c "import importlib.util; mods=('torch','pyg_lib','torch_geometric'); print(int(all(importlib.util.find_spec(m) is not None for m in mods)))" 2>/dev/null || echo 0)

# set environment variable for documentation
export JUPYTER_PLATFORM_DIRS=1

##########################################################
# Coverage artifacts (local-only; should be gitignored)
##########################################################
ARTIFACTS_DIR ?= artifacts
COV_DIR ?= $(ARTIFACTS_DIR)/coverage
LOG_DIR ?= $(ARTIFACTS_DIR)/logs

UNIT_COV_DIR ?= $(COV_DIR)/unit
DOCTEST_COV_DIR ?= $(COV_DIR)/doctests
BOOKTEST_COV_DIR ?= $(COV_DIR)/booktests

ensure_artifacts:
	@mkdir -p $(UNIT_COV_DIR) $(DOCTEST_COV_DIR) $(BOOKTEST_COV_DIR) $(LOG_DIR)

##########################################################
# utilities
##########################################################
# This helps locate generated or local-only folders like build, .pytest_cache, etc.
find_local_only_files:
	chmod +x scripts/find_local_only_folders.sh
	./scripts/find_local_only_folders.sh

clean_local_only_files:
	rm -fr test/booktests/.ipynb_checkpoints/ .pytest_cache/ .ruff_cache/ __pycache__/ */__pycache__/ */*/__pycache__/ raw.githubusercontent.com/ */raw.githubusercontent.com/ */*/raw.githubusercontent.com/ site/ build/ .pdm-build/ artifacts/logs/ artifacts/booktests/ */*/logs/ */*/runinfo/
	chmod +x scripts/find_local_only_folders.sh > /dev/null 2>&1
	for f in $(shell ./scripts/find_local_only_folders.sh > /dev/null 2>&1); do \
		rm -f "$$f"; > /dev/null 2>&1; \
	done

clean_coverage:
	rm -fr artifacts/coverage/ .coverage* test/booktests/.coverage*

TEST_STYLE_PATH ?= test
# Check test/test_*.py against two suite conventions: (1) written as a
# unittest.TestCase subclass ("object class"), not bare pytest functions;
# (2) named test_<area>_*.py where <area> is the qmcpy subpackage under test
# (dd ft ig kn sc tm ut) or a cross-cutting bucket (ee sr).
# Informational by default; pass --strict to make it fail
# (e.g. STRICT=--strict make check_test_style).
check_test_style:
	@$(PYTHON) scripts/check_test_style.py $(TEST_STYLE_PATH) $(STRICT)

ASSERT_PATH ?= qmcpy
ASSERT_DIFF_BASE ?= develop
ASSERT_EXCEPTION ?= AssertionError
ASSERT_CONVERT_ARGS ?=

check_libcst_dependency:
	@$(PYTHON) -c "import libcst" 2>/dev/null || { \
		echo 'Missing LibCST. Install the test tools with: $(PYTHON) -m pip install -e ".[test]"'; \
		exit 127; \
	}

check_assert_codemod_dependency: check_libcst_dependency

convert_asserts: check_assert_codemod_dependency
	$(PYTHON) scripts/convert_asserts.py --exception "$(ASSERT_EXCEPTION)" $(ASSERT_CONVERT_ARGS) $(ASSERT_PATH)

check_asserts: check_assert_codemod_dependency
	@$(PYTHON) scripts/convert_asserts.py --exception "$(ASSERT_EXCEPTION)" --check $(ASSERT_CONVERT_ARGS) $(ASSERT_PATH)

convert_asserts_changed: check_assert_codemod_dependency
	@$(PYTHON) scripts/convert_asserts.py --diff "$(ASSERT_DIFF_BASE)" --exception "$(ASSERT_EXCEPTION)" $(ASSERT_CONVERT_ARGS)

check_asserts_changed: check_assert_codemod_dependency
	@$(PYTHON) scripts/convert_asserts.py --diff "$(ASSERT_DIFF_BASE)" --exception "$(ASSERT_EXCEPTION)" --check $(ASSERT_CONVERT_ARGS)

DOCSTRING_PATH ?= qmcpy
DOCSTRING_BASE ?= origin/develop
# pydoclint is a `docs` extra, not `test`: `pip install -e ".[test]"` alone
# won't provide it. Prefer PATH (fast, common case); fall back to the same
# bin/ directory as $(PYTHON) resolved to, which still finds it even when
# the qmcpy conda env isn't the active shell environment (mirrors how
# $(PYTHON) itself is resolved, above). check_pydoclint_dependency gives a
# clear message instead of a bare "command not found" if it's genuinely
# not installed anywhere.
PYDOCLINT ?= $(shell command -v pydoclint 2>/dev/null || echo "$(dir $(PYTHON))pydoclint")
PYDOCLINT_ARGS ?= -q
DOCSTRING_TYPE_PATH ?= qmcpy
DOCSTRING_TYPE_DIFF_BASE ?= develop
DOCSTRING_TYPE_ARGS ?=
PUBLIC_API_TYPE_PATH ?= qmcpy
PUBLIC_API_TYPE_DIFF_BASE ?= develop
PUBLIC_API_ANNOTATE_ARGS ?=
DOCSTRING_SYNC_ARGS ?=
# Two-part docstring check for public APIs under qmcpy/:
#  1. scripts/check_docstring.py, formatting: a one-line summary before the
#     first section, no NumPy-style "-----" section underlines, a blank line
#     before every Args:/Returns:/... header, canonical "Name:" headers, and
#     public objects with no docstring (pass --skip-missing via
#     CHECK_DOCSTRING_ARGS to check style only). It also prints a second summary
#     restricted to files changed relative to DOCSTRING_BASE.
#  2. pydoclint (config in pyproject.toml [tool.pydoclint]), content: every
#     parameter and return value is documented and matches the signature, in
#     Google form.
# Informational by default; pass --strict (STRICT=--strict make check_docstring)
# to make both parts fail the build.
check_pydoclint_dependency:
	@command -v "$(PYDOCLINT)" >/dev/null 2>&1 || { \
		echo 'Missing pydoclint (it is a `docs` extra, not `test`). Install with: $(PYTHON) -m pip install "pydoclint>=0.5.0"'; \
		exit 127; \
	}

check_docstring: check_pydoclint_dependency
	@$(PYTHON) scripts/check_docstring.py $(DOCSTRING_PATH) --diff $(DOCSTRING_BASE) $(CHECK_DOCSTRING_ARGS) $(STRICT)
	@out="$$($(PYDOCLINT) $(PYDOCLINT_ARGS) $(DOCSTRING_PATH) 2>&1)"; rc=$$?; \
	[ -z "$$out" ] || printf '\n%s\n' "$$out"; \
	$(if $(STRICT),exit $$rc,true)

# Ratchet gate: check_docstring/pydoclint/annotate_public_api_types are
# informational (existing backlog is large, see PR #613 review F9/F10), but
# this fails if a change increases any of their full-tree violation counts
# above scripts/baseline_counts.json. Run with --update after intentionally
# reducing (or, with justification, increasing) one of the counts.
# Also runs a second, independent --diff-scoped check: a whole-repo total
# can improve while a PR's own changed files pick up a brand-new violation
# (or trade one pre-existing violation for a different new one, a tie the
# whole-repo count alone can't see): this catches that case even when it
# does.
BASELINE_DIFF_BASE ?= develop

check_baseline: check_pydoclint_dependency
	@$(PYTHON) scripts/check_baseline.py --diff "$(BASELINE_DIFF_BASE)"

check_baseline_update:
	@$(PYTHON) scripts/check_baseline.py --update

REFERENCES_STYLE_PATH ?=
REFERENCES_STYLE_ARGS ?=
# Check that "References" / bibliography sections in qmcpy/ docstrings,
# *.md files, and demos/**/*.ipynb notebooks use this project's house
# citation style: IEEE numbered brackets ([1], [2], ...), in citation
# order. See scripts/check_ref_style.py's module docstring for
# exact scope (generated docs/ copies and paper/ are excluded) and for
# what each finding category means.
# STRICT=--strict fails the build on all issues except unused references.
check_ref_style:
	@$(PYTHON) scripts/check_ref_style.py $(REFERENCES_STYLE_PATH) $(REFERENCES_STYLE_ARGS) $(STRICT)

# Remind authors when a changed demo has no References section.
check_demo_references:
	@$(PYTHON) scripts/check_demo_references.py --diff "$(QUALITY_DIFF_BASE)"

NOTEBOOK_EXECUTION_PATH ?=
NOTEBOOK_EXECUTION_ARGS ?=
# Prefer the fetched target when the local develop branch is stale or absent.
QUALITY_DIFF_BASE = $(shell git rev-parse --verify refs/remotes/origin/develop 2>/dev/null || echo develop)
NOTEBOOK_EXECUTION_DIFF_BASE ?= $(QUALITY_DIFF_BASE)

# Check that every code cell in demos/**/*.ipynb has a sequential
# execution_count (1, 2, 3, ... with no gaps or out-of-order numbers) and no
# cell has a saved error output: evidence the notebook was actually run
# top-to-bottom in one pass before saving, not edited/reordered after a
# partial run. See scripts/check_notebook_execution.py's module docstring.
# Informational by default; pass --strict (STRICT=--strict make
# check_notebook_execution) to make it fail the build.
check_notebook_execution:
	@$(PYTHON) scripts/check_notebook_execution.py $(NOTEBOOK_EXECUTION_PATH) $(NOTEBOOK_EXECUTION_ARGS) $(STRICT)

# Same check as check_notebook_execution, but only on notebooks that changed
# relative to NOTEBOOK_EXECUTION_DIFF_BASE (committed on the branch, modified
# in the working tree, or untracked).
check_notebook_execution_changed:
	@$(PYTHON) scripts/check_notebook_execution.py --diff "$(NOTEBOOK_EXECUTION_DIFF_BASE)" $(NOTEBOOK_EXECUTION_ARGS) $(STRICT)

# Applies only the unambiguous, purely mechanical fixes that
# check_ref_style flags (a docstring's `**References**` header
# missing its colon, and `$[N]$` -> `[N]`); everything else it finds is
# reported but left for a human: see the script's docstring for why
# auto-rewriting free-text citations is not attempted.
fix_ref_style:
	$(PYTHON) scripts/check_ref_style.py $(REFERENCES_STYLE_PATH) --fix $(REFERENCES_STYLE_ARGS)

REFERENCES_STYLE_DIFF_BASE ?= $(QUALITY_DIFF_BASE)

# Same check as check_ref_style, but only on qmcpy/*.py, *.md, and
# demos/**/*.ipynb files that changed relative to REFERENCES_STYLE_DIFF_BASE
# (committed on the branch, modified in the working tree, or untracked).
check_ref_style_changed:
	@$(PYTHON) scripts/check_ref_style.py --diff "$(REFERENCES_STYLE_DIFF_BASE)" $(REFERENCES_STYLE_ARGS) $(STRICT)

LATEX_MATH_PATH ?=
LATEX_MATH_ARGS ?=
LATEX_MATH_DIFF_BASE ?= develop

# Flags a LaTeX math command (\boldsymbol, \int, \alpha, ...) that appears
# outside a $...$ / $$...$$ / \begin{...}...\end{...} math-mode span in
# qmcpy/ docstrings, *.md files, and demos/**/*.ipynb notebooks: such a
# command renders as literal garbled text in built HTML/notebooks, not math.
# There is no fix_ target: deciding exactly what span to wrap in $...$ is a
# judgment call, not a mechanical rewrite: see
# scripts/check_latex_math.py's module docstring for why this check is
# deliberately narrow (a bare LaTeX command only, not "does this prose look
# like it should be math"). Informational by default; pass --strict
# (STRICT=--strict make check_latex_math) to make it fail the build.
check_latex_math:
	@$(PYTHON) scripts/check_latex_math.py $(LATEX_MATH_PATH) $(LATEX_MATH_ARGS) $(STRICT)

# Same check as check_latex_math, but only on files that changed relative to
# LATEX_MATH_DIFF_BASE (committed on the branch, modified in the working
# tree, or untracked).
check_latex_math_changed:
	@$(PYTHON) scripts/check_latex_math.py --diff "$(LATEX_MATH_DIFF_BASE)" $(LATEX_MATH_ARGS) $(STRICT)

# Same fixes as fix_ref_style, but scoped to files changed relative to
# REFERENCES_STYLE_DIFF_BASE: the quick one to run before opening a PR.
fix_ref_style_changed:
	$(PYTHON) scripts/check_ref_style.py --diff "$(REFERENCES_STYLE_DIFF_BASE)" --fix $(REFERENCES_STYLE_ARGS)

DOCSTRING_INDENT_PATH ?=
DOCSTRING_INDENT_ARGS ?=
DOCSTRING_INDENT_DIFF_BASE ?= develop

# Check that every Google-style docstring section (Args:, Returns:,
# Examples:, References:, ...) has its body indented deeper than its own
# header line. A body at the SAME indent as the header is not recognised as
# belonging to the section by mkdocstrings' Google docstring parser, which is
# why e.g. an Examples: section's >>> lines can fail to render as a doctest
# block in the built HTML even though they look fine in an IDE. See
# scripts/check_docstring_indent.py's module docstring for details.
# Informational by default; pass --strict (STRICT=--strict make
# check_docstring_indent) to make it fail the build.
check_docstring_indent:
	@$(PYTHON) scripts/check_docstring_indent.py $(DOCSTRING_INDENT_PATH) $(DOCSTRING_INDENT_ARGS) $(STRICT)

# Same check, but only on qmcpy/*.py files that changed relative to
# DOCSTRING_INDENT_DIFF_BASE (committed on the branch, modified in the
# working tree, or untracked).
check_docstring_indent_changed:
	@$(PYTHON) scripts/check_docstring_indent.py --diff "$(DOCSTRING_INDENT_DIFF_BASE)" $(DOCSTRING_INDENT_ARGS) $(STRICT)

# Shifts a flagged section's body right by a constant number of spaces so its
# least-indented line sits one level deeper than the header: this never
# changes indentation relative to other lines already in the block (a nested
# doctest continuation or wrapped array repr keeps its own relative offset),
# and the docstring's closing quote is never touched.
fix_docstring_indent:
	$(PYTHON) scripts/check_docstring_indent.py $(DOCSTRING_INDENT_PATH) --fix $(DOCSTRING_INDENT_ARGS)

fix_docstring_indent_changed:
	$(PYTHON) scripts/check_docstring_indent.py --diff "$(DOCSTRING_INDENT_DIFF_BASE)" --fix $(DOCSTRING_INDENT_ARGS)

add_docstring_arg_types:
	$(PYTHON) scripts/add_docstring_arg_types.py $(DOCSTRING_TYPE_ARGS) $(DOCSTRING_TYPE_PATH)

add_docstring_arg_types_changed:
	@$(PYTHON) scripts/add_docstring_arg_types.py --diff "$(DOCSTRING_TYPE_DIFF_BASE)" --root "$(DOCSTRING_TYPE_PATH)" $(DOCSTRING_TYPE_ARGS)

check_docstring_arg_types_changed:
	$(PYTHON) scripts/add_docstring_arg_types.py --diff "$(DOCSTRING_TYPE_DIFF_BASE)" --root "$(DOCSTRING_TYPE_PATH)" --check $(DOCSTRING_TYPE_ARGS)

annotate_public_api_types_changed: check_libcst_dependency
	$(PYTHON) -m scripts.annotate_public_api_types --diff "$(PUBLIC_API_TYPE_DIFF_BASE)" --root "$(PUBLIC_API_TYPE_PATH)" $(PUBLIC_API_ANNOTATE_ARGS)

sync_docstring_types_changed:
	$(PYTHON) scripts/add_docstring_arg_types.py --diff "$(PUBLIC_API_TYPE_DIFF_BASE)" --root "$(PUBLIC_API_TYPE_PATH)" --include-outputs --overwrite-existing $(DOCSTRING_SYNC_ARGS)

check_public_api_types_changed: check_libcst_dependency
	@status=0; \
	$(PYTHON) -m scripts.annotate_public_api_types --diff "$(PUBLIC_API_TYPE_DIFF_BASE)" --root "$(PUBLIC_API_TYPE_PATH)" --check $(PUBLIC_API_ANNOTATE_ARGS) || status=$$?; \
	$(PYTHON) scripts/add_docstring_arg_types.py --diff "$(PUBLIC_API_TYPE_DIFF_BASE)" --root "$(PUBLIC_API_TYPE_PATH)" --include-outputs --overwrite-existing --check $(DOCSTRING_SYNC_ARGS) || { code=$$?; if [ $$code -gt $$status ]; then status=$$code; fi; }; \
	exit $$status

# Same checks as check_docstring, but only on qmcpy/*.py files that changed
# relative to DOCSTRING_BASE (committed, staged/unstaged, and untracked).
check_docstring_changed: check_pydoclint_dependency
	@set -e; \
	changed_files="$$( \
		{ \
			git diff --name-only --diff-filter=ACMR "$(DOCSTRING_BASE)...HEAD" -- 'qmcpy/*.py' 2>/dev/null || true; \
			git diff --name-only --diff-filter=ACMR HEAD -- 'qmcpy/*.py'; \
			git ls-files --others --exclude-standard -- 'qmcpy/*.py'; \
		} | sort -u \
	)"; \
	if [ -z "$$changed_files" ]; then \
		echo "  - No changed qmcpy/*.py files relative to $(DOCSTRING_BASE)."; \
	else \
		file_count=$$(printf '%s\n' "$$changed_files" | wc -l | tr -d ' '); \
		echo "  - Checking docstrings on $$file_count changed qmcpy file(s) relative to $(DOCSTRING_BASE)."; \
		$(PYTHON) scripts/check_docstring.py $$changed_files $(CHECK_DOCSTRING_ARGS) $(STRICT); \
		out="$$($(PYDOCLINT) $(PYDOCLINT_ARGS) $$changed_files 2>&1)"; rc=$$?; \
		[ -z "$$out" ] || printf '\n%s\n' "$$out"; \
		$(if $(STRICT),test $$rc -eq 0,true); \
	fi

##########################################################
# Doctests
##########################################################
# Each of these targets collects one test. Avoid starting a pool of idle workers.
doctests_gpytorch doctests_botorch doctests_mpmc: PYTEST_XDIST =

doctests_minimal: ensure_artifacts
	@mkdir -p $(DOCTEST_COV_DIR)/minimal
	COVERAGE_FILE=$(DOCTEST_COV_DIR)/minimal/.coverage \
	$(PYTHON) -m pytest $(PYTEST_XDIST) -x --cov qmcpy/ --cov-report term --cov-report json:$(DOCTEST_COV_DIR)/minimal/coverage.json --no-header --cov-append \
		--doctest-modules qmcpy/ \
		--ignore qmcpy/fast_transform/ft_pytorch.py \
		--ignore qmcpy/stopping_criterion/pf_gp_ci.py \
		--ignore qmcpy/kernel/ \
		--ignore qmcpy/util/dig_shift_invar_ops.py \
		--ignore qmcpy/util/shift_invar_ops.py \
		--ignore qmcpy/util/exact_gpytorch_regression_model.py \
		--ignore qmcpy/integrand/umbridge_wrapper.py \
		--ignore qmcpy/true_measure/pymc_wrapper.py \
		--ignore qmcpy/integrand/hartmann6d.py \
		--ignore qmcpy/discrete_distribution/mpmc/ \

doctests_torch: ensure_artifacts
	@mkdir -p $(DOCTEST_COV_DIR)/torch
	COVERAGE_FILE=$(DOCTEST_COV_DIR)/torch/.coverage \
	$(PYTHON) -m pytest $(PYTEST_XDIST) -x --cov qmcpy/ --cov-report term --cov-report json:$(DOCTEST_COV_DIR)/torch/coverage.json --no-header --cov-append \
		--doctest-modules qmcpy/fast_transform/ft_pytorch.py \
		--doctest-modules qmcpy/kernel/*.py \
		--doctest-modules qmcpy/util/dig_shift_invar_ops.py \
		--doctest-modules qmcpy/util/shift_invar_ops.py \

doctests_gpytorch: ensure_artifacts
	@mkdir -p $(DOCTEST_COV_DIR)/gpytorch
	COVERAGE_FILE=$(DOCTEST_COV_DIR)/gpytorch/.coverage \
	$(PYTHON) -m pytest $(PYTEST_XDIST) -x --cov qmcpy/ --cov-report term --cov-report json:$(DOCTEST_COV_DIR)/gpytorch/coverage.json --no-header --cov-append \
		--doctest-modules qmcpy/stopping_criterion/pf_gp_ci.py \

doctests_botorch: ensure_artifacts
	@mkdir -p $(DOCTEST_COV_DIR)/botorch
	COVERAGE_FILE=$(DOCTEST_COV_DIR)/botorch/.coverage \
	$(PYTHON) -m pytest $(PYTEST_XDIST) -x --cov qmcpy/ --cov-report term --cov-report json:$(DOCTEST_COV_DIR)/botorch/coverage.json --no-header --cov-append \
		--doctest-modules qmcpy/integrand/hartmann6d.py \

doctests_pymc: ensure_artifacts
	@mkdir -p $(DOCTEST_COV_DIR)/pymc
	COVERAGE_FILE=$(DOCTEST_COV_DIR)/pymc/.coverage \
	$(PYTHON) -m pytest $(PYTEST_XDIST) -x --cov qmcpy/ --cov-report term --cov-report json:$(DOCTEST_COV_DIR)/pymc/coverage.json --no-header --cov-append \
		--doctest-modules qmcpy/true_measure/pymc_wrapper.py \

doctests_mpmc:
	@mkdir -p $(DOCTEST_COV_DIR)/mpmc
	COVERAGE_FILE=$(DOCTEST_COV_DIR)/mpmc/.coverage \
	$(PYTHON) -m pytest $(PYTEST_XDIST) -x --cov qmcpy/ --cov-report term --cov-report json:$(DOCTEST_COV_DIR)/mpmc/coverage.json --no-header --cov-append \
		--doctest-modules qmcpy/discrete_distribution/mpmc/*.py \

doctests_umbridge: ensure_artifacts # https://github.com/UM-Bridge/umbridge/issues/96
	@mkdir -p $(DOCTEST_COV_DIR)/umbridge
	@docker --version
	COVERAGE_FILE=$(DOCTEST_COV_DIR)/umbridge/.coverage \
	$(PYTHON) -m pytest $(PYTEST_XDIST) -x --cov qmcpy/ --cov-report term --cov-report json:$(DOCTEST_COV_DIR)/umbridge/coverage.json --no-header --cov-append \
		--doctest-modules qmcpy/integrand/umbridge_wrapper.py \

doctests_markdown:
	@phmutest docs/*.md --replmode --log -c


# Include the PyMC examples in local aggregates when the optional stack is installed.
PYMC_DOCTEST_TARGET := $(shell $(PYTHON) -c "from importlib.util import find_spec; print('doctests_pymc' if find_spec('pymc') and find_spec('pytensor') else '')" 2>/dev/null)

doctests_no_docker_no_mpmc: doctests_minimal doctests_torch doctests_gpytorch doctests_botorch $(PYMC_DOCTEST_TARGET)

doctests_no_docker: doctests_minimal doctests_torch doctests_gpytorch doctests_botorch $(PYMC_DOCTEST_TARGET) doctests_mpmc

doctests_no_mpmc: doctests_minimal doctests_torch doctests_gpytorch doctests_botorch $(PYMC_DOCTEST_TARGET) doctests_umbridge

doctests: doctests_markdown doctests_minimal doctests_torch doctests_gpytorch doctests_botorch $(PYMC_DOCTEST_TARGET) doctests_umbridge doctests_mpmc

# Opt-in workflow checks on macOS or Linux. See docs/ci-testing.md.
.PHONY: lint_ci simulate_ci
lint_ci:
	@PATH="$(dir $(PYTHON)):$$PATH" actionlint .github/workflows/alltests.yml .github/workflows/unittests.yml

simulate_ci:
	@$(PYTHON) test/ci/simulate.py -v

simulate_ci_%:
	@$(PYTHON) test/ci/simulate.py -v WorkflowTests.test_$*

##########################################################
# Unit Tests in `test/` folder (OFFICIAL coverage)
##########################################################
# To report the 20 slowest pytest phases (setup, call, or teardown), run
#   make unittests PYTEST_EXTRA_ARGS=--durations=20
unittests: ensure_artifacts
	@mkdir -p $(UNIT_COV_DIR)
	@COVERAGE_FILE=$(UNIT_COV_DIR)/.coverage \
	$(PYTHON) -m pytest $(PYTEST_XDIST) -x $(PYTEST_EXTRA_ARGS) \
		--junitxml=$(UNIT_COV_DIR)/junit.xml \
		--cov=qmcpy \
		--cov-report term \
		--cov-report json:$(UNIT_COV_DIR)/coverage.json \
		--no-header \
		test/ -W ignore::DeprecationWarning

# Core unit tests only: skips test/booktests/ (needs the notebook stack); other
# modules self-skip via pytest.importorskip. Pairs with the `test_core` extra so
# interpreters at the `requires-python` floor can run this. Unlike `unittests`
# this omits -x: on a compatibility run the full list of failures is the point.
unittests_core: ensure_artifacts
	@mkdir -p $(UNIT_COV_DIR)
	COVERAGE_FILE=$(UNIT_COV_DIR)/.coverage \
	$(PYTHON) -m pytest $(PYTEST_XDIST) $(PYTEST_EXTRA_ARGS) \
		--junitxml=$(UNIT_COV_DIR)/junit.xml \
		--cov=qmcpy \
		--cov-report term \
		--cov-report json:$(UNIT_COV_DIR)/coverage.json \
		--no-header -rs \
		--ignore=test/booktests \
		test/ -W ignore::DeprecationWarning

# Use after a full unit run. Select standard or core for the smaller CI suites.
TEST_PROFILE ?= all
.PHONY: check_test_health
check_test_health:
	@$(PYTHON) scripts/check_test_health.py "$(UNIT_COV_DIR)" "$(TEST_PROFILE)"

tests_no_docker_no_mpmc: doctests_no_docker_no_mpmc unittests coverage

##########################################################
# Unit Tests for `*.ipynb` in `demos/` folder
##########################################################
generate_booktests:
	@echo "\nGenerating missing booktest files..."
	cd test/booktests/ && $(PYTHON) generate_test.py --check-missing

check_colab_notebooks:  # faster
	$(PYTHON) -m scripts.check_colab_notebooks --strict

.PHONY: qmcpy_bib
qmcpy_bib:  # update cite_qmcpy.bib and the README JOSS citation (docs/citing.md), options in BIB_ARGS
	$(PYTHON) scripts/make_qmcpy_bib.py --cite-file cite_qmcpy.bib --readme README.md $(BIB_ARGS)

check_colab_notebooks_smoke:  # slower; executes bootstrap + a few cells of every enabled notebook
	$(PYTHON) -m scripts.smoke_test_colab_notebooks --cells-after-bootstrap $(SMOKE_CODE_CELLS)

# Preview first. RUN=1 executes full demos, including their external commands.
.PHONY: refresh_notebooks refresh_notebooks_changed compare_notebook_outputs
refresh_notebooks refresh_notebooks_changed compare_notebook_outputs:
	@$(PYTHON) -m scripts.refresh_notebooks \
		$(if $(filter refresh_notebooks_changed,$@),--changed) \
		$(if $(JOBS),--jobs "$(JOBS)") \
		$(if $(filter compare_notebook_outputs,$@),--compare $(if $(filter 1,$(DETAILS)),--details),$(if $(filter 1,$(RUN)),--run)) \
		$(if $(NOTEBOOK),--notebook "$(NOTEBOOK)") $(if $(NOTEBOOK_BASE),--base "$(NOTEBOOK_BASE)")

harden_colab_notebook:  # Add Colab setup using the manifest git_ref by default
	@if [ -n "$(NOTEBOOK)" ]; then \
		if [ -n "$(FORCE)" ]; then \
			$(PYTHON) -m scripts.harden_colab_notebook --notebook "$(NOTEBOOK)" --force; \
		else \
			$(PYTHON) -m scripts.harden_colab_notebook --notebook "$(NOTEBOOK)"; \
		fi; \
	elif [ -n "$(FORCE)" ]; then \
		$(PYTHON) -m scripts.harden_colab_notebook --force; \
	else \
		$(PYTHON) -m scripts.harden_colab_notebook --all-unclassified; \
	fi

report_colab_notebook_patterns:
	$(PYTHON) -m scripts.report_colab_notebook_patterns

open_colab_notebook:  # Open NOTEBOOK in Colab from the current branch, but only when it differs from COLAB_BASE (default develop); usage: make open_colab_notebook NOTEBOOK=demos/foo.ipynb [COLAB_BASE=develop]
	@nb="$(NOTEBOOK)"; nb="$${nb#./}"; base="$${COLAB_BASE:-develop}"; \
	if [ -z "$$nb" ]; then echo "Usage: make open_colab_notebook NOTEBOOK=demos/path/to.ipynb [COLAB_BASE=develop]"; exit 2; fi; \
	case "$$nb" in *.ipynb) ;; *) echo "Not a .ipynb file: $$nb"; exit 2;; esac; \
	branch=$$(git rev-parse --abbrev-ref HEAD); \
	slug=$$($(PYTHON) -c "import json; wprint(json.load(open('scripts/colab_notebooks_manifest.json'))['repo'])" 2>/dev/null); \
	[ -n "$$slug" ] || slug=$$(git remote get-url origin 2>/dev/null | sed -E 's#(git@github\.com:|https://github\.com/)##; s#\.git$$##'); \
	if [ -z "$$slug" ]; then echo "Cannot determine the GitHub owner/repo (manifest 'repo' or 'origin' remote)."; exit 1; fi; \
	git fetch -q origin "$$base" "$$branch" 2>/dev/null || true; \
	if ! git rev-parse -q --verify "origin/$$branch" >/dev/null; then \
		echo "Branch '$$branch' is not on origin: push it first (Colab loads notebooks from GitHub)."; exit 1; \
	fi; \
	if ! git rev-parse -q --verify "origin/$$base" >/dev/null; then \
		echo "Base '$$base' is not a branch on origin: set COLAB_BASE to a pushed branch (e.g. develop)."; exit 1; \
	fi; \
	if ! git ls-tree -r --name-only "origin/$$branch" | grep -qxF "$$nb"; then \
		echo "'$$nb' is not committed on origin/$$branch: commit and push it first."; exit 1; \
	fi; \
	git diff --quiet "origin/$$branch" -- "$$nb" || \
		echo "note: local '$$nb' differs from origin/$$branch; Colab shows the pushed version."; \
	if [ "$$branch" = "$$base" ]; then \
		ref="$$base"; echo "On '$$base': opening the $$base version."; \
	elif ! git ls-tree -r --name-only "origin/$$base" | grep -qxF "$$nb"; then \
		ref="$$branch"; echo "'$$nb' is new (not on origin/$$base): opening the '$$branch' version."; \
	elif git diff --quiet "origin/$$base" "origin/$$branch" -- "$$nb"; then \
		ref="$$base"; echo "'$$nb' is unchanged vs origin/$$base: the standard badge covers it; opening the $$base version."; \
	else \
		ref="$$branch"; echo "'$$nb' differs from origin/$$base: opening the '$$branch' version."; \
	fi; \
	url="https://colab.research.google.com/github/$$slug/blob/$$ref/$$nb"; \
	echo "$$url"; \
	$(PYTHON) -m webbrowser "$$url" >/dev/null 2>&1 || echo "(could not auto-open a browser; copy the URL above)"

open_colab_notebook_gist:  # Upload NOTEBOOK from the working tree to a throwaway secret gist and open it in Colab (needs the gh CLI); usage: make open_colab_notebook_gist NOTEBOOK=demos/foo.ipynb
	@nb="$(NOTEBOOK)"; nb="$${nb#./}"; \
	if [ -z "$$nb" ]; then echo "Usage: make open_colab_notebook_gist NOTEBOOK=demos/path/to.ipynb"; exit 2; fi; \
	if [ ! -f "$$nb" ]; then echo "No such file: $$nb"; exit 2; fi; \
	case "$$nb" in *.ipynb) ;; *) echo "Not a .ipynb file: $$nb"; exit 2;; esac; \
	if ! command -v gh >/dev/null 2>&1; then \
		echo "The 'gh' CLI is required (https://cli.github.com), then run 'gh auth login'."; exit 1; \
	fi; \
	base=$$(basename "$$nb"); \
	url=$$(gh gist create --desc "qmcpy Colab preview of $$nb (safe to delete)" "$$nb") || exit 1; \
	id=$${url##*/}; \
	login=$$(gh api user -q .login 2>/dev/null); \
	colab="https://colab.research.google.com/gist/$${login:+$$login/}$$id/$$base"; \
	echo "gist (secret):    $$url"; \
	echo "colab:            $$colab"; \
	echo "delete when done: gh gist delete $$id"; \
	echo "note: sibling .py helpers won't resolve from a gist; the bootstrap cell falls back to develop."; \
	$(PYTHON) -m webbrowser "$$colab" >/dev/null 2>&1 || echo "(could not auto-open a browser; copy the colab URL above)"

open_notebook:  # Open NOTEBOOK from the working tree in local JupyterLab; usage: make open_notebook NOTEBOOK=demos/foo.ipynb
	@nb="$(NOTEBOOK)"; nb="$${nb#./}"; \
	if [ -z "$$nb" ]; then echo "Usage: make open_notebook NOTEBOOK=demos/path/to.ipynb"; exit 2; fi; \
	if [ ! -f "$$nb" ]; then echo "No such file: $$nb"; exit 2; fi; \
	case "$$nb" in *.ipynb) ;; *) echo "Not a .ipynb file: $$nb"; exit 2;; esac; \
	if command -v jupyter >/dev/null 2>&1; then exec jupyter lab "$$nb"; \
	else exec $(PYTHON) -m jupyterlab "$$nb"; fi

check_booktests:
	rm -fr demos/.ipynb_checkpoints/*checkpoint.ipynb && \
	find demos -name '*.ipynb' | while read nb; do \
		base=$$(basename "$$nb" .ipynb); \
		test_base=$$(echo "$$base" | sed 's/[-.]/_/g'); \
		if echo "$$nb" | grep -q "Parslfest_2025"; then \
			continue; \
		fi; \
		if echo "$$base" | grep -q "tmp" || echo "$$base" | grep -q "^sc_"; then \
			continue; \
		fi; \
		if ! ls test/booktests/tb_"$$test_base".py > /dev/null 2>&1; then \
			echo "    Missing test for: $$nb -> Expected: test/booktests/tb_$$test_base.py"; \
		fi; \
	done
	@echo "Total notebooks:  $$(find demos -name '*.ipynb' | wc -l)"
	@echo "Total test files: $$(find test/booktests -name 'tb_*.py' | wc -l)"

tests_no_mpmc: doctests_no_mpmc unittests coverage

booktests_no_docker: check_booktests generate_booktests clean_local_only_files ensure_artifacts
	@echo "\nNotebook tests"
	@mkdir -p $(BOOKTEST_COV_DIR)
	set -e && \
	cd test/booktests/ && \
	if [ -z "$(TESTS)" ]; then \
		PYTHONWARNINGS="ignore::UserWarning,ignore::DeprecationWarning,ignore::FutureWarning,ignore::ImportWarning" \
		COVERAGE_FILE=../../$(BOOKTEST_COV_DIR)/.coverage \
		$(PYTHON) -W ignore -m coverage run --append --source=../../qmcpy/ -m unittest discover -s . -p "*.py" -v --failfast; \
	else \
		PYTHONWARNINGS="ignore::UserWarning,ignore::DeprecationWarning,ignore::FutureWarning,ignore::ImportWarning" \
		COVERAGE_FILE=../../$(BOOKTEST_COV_DIR)/.coverage \
		$(PYTHON) -W ignore -m coverage run --append --source=../../qmcpy/ -m unittest $(TESTS) -v --failfast; \
	fi && \
	cd ../..

# coverage is done in function run_single_test() in test/booktests/parsl_test_runner.py
booktests_parallel_no_docker: check_booktests generate_booktests clean_local_only_files
	@echo "\nNotebook tests with Parsl"
	cd test/booktests/ && \
	rm -fr *.eps *.jpg *.pdf *.png *.part *.txt *.log && rm -fr logs && rm -fr runinfo prob_failure_gp_ci_plots && \
	PYTHONWARNINGS="ignore::UserWarning,ignore::DeprecationWarning,ignore::FutureWarning,ignore::ImportWarning" \
	$(PYTHON) parsl_test_runner.py $(TESTS) -v --failfast && \
	cd ../..

# Windows-compatible parallel booktests using pytest-xdist instead of Parsl
booktests_parallel_pytest: check_booktests generate_booktests clean_local_only_files ensure_artifacts
	@mkdir -p $(BOOKTEST_COV_DIR)
	cd test/booktests/ && \
	PYTHONWARNINGS="ignore::UserWarning,ignore::DeprecationWarning,ignore::FutureWarning,ignore::ImportWarning" \
	COVERAGE_FILE=../../$(BOOKTEST_COV_DIR)/.coverage \
	$(PYTHON) -W ignore -m pytest $(PYTEST_XDIST) $(PYTEST) -v tb_*.py \
		--cov=qmcpy \
		--cov-append \
		--cov-report=term \
		--cov-report=json:../../$(BOOKTEST_COV_DIR)/coverage.json && \
	cd ../..

##########################################################
# Combinations of Above Tests
##########################################################
tests:
	set -e && $(MAKE) doctests && $(MAKE) unittests && $(MAKE) coverage

tests_no_docker:
	@echo "Running environment cleanup for invalid distributions (dry-run will be skipped, applying changes)..."
	@if [ "$(WITH_MPMC)" = "1" ] || [ "$(HAS_MPMC)" = "1" ]; then \
		DOCTESTS_TARGET=doctests_no_docker; \
		UNITTESTS_ARGS=""; \
	else \
		DOCTESTS_TARGET=doctests_no_docker_no_mpmc; \
		UNITTESTS_ARGS="--ignore=test/test_dd_mpmc.py"; \
	fi && \
	set -e && $(MAKE) $$DOCTESTS_TARGET && $(MAKE) unittests PYTEST_EXTRA_ARGS="$$UNITTESTS_ARGS"

# Fast test target: run doctests, unittests, booktests concurrently
tests_fast:
	@echo "Running fast tests: doctests and unittests concurrently (splitting CPU cores)."
	@set -e; \
	$(MAKE) clean_local_only_files clean_coverage; \
	if [ "$(WITH_MPMC)" = "1" ] || [ "$(HAS_MPMC)" = "1" ]; then \
		DOCTESTS_TARGET=doctests_no_docker; \
		UNITTESTS_ARGS=""; \
	else \
		DOCTESTS_TARGET=doctests_no_docker_no_mpmc; \
		UNITTESTS_ARGS="--ignore=test/test_dd_mpmc.py"; \
	fi; \
	$(MAKE) $$DOCTESTS_TARGET & doctests_pid=$$!; \
	$(MAKE) unittests PYTEST_EXTRA_ARGS="$$UNITTESTS_ARGS" & unittests_pid=$$!; \
	$(MAKE) booktests_parallel_no_docker & booktests_pid=$$!; \
	status=0; \
	wait $$doctests_pid || status=$$?; \
	wait $$unittests_pid || status=$$?; \
	wait $$booktests_pid || status=$$?; \
	exit $$status
	$(MAKE) coverage

##########################################################
# Local Coverage Reports and Tools
##########################################################
coverage: ensure_artifacts # https://github.com/marketplace/actions/coverage-badge
	@echo ""
	@echo "============================================================"
	@echo "OFFICIAL COVERAGE REPORT (UNIT TESTS ONLY)"
	@echo "Source: $(UNIT_COV_DIR)/.coverage"
	@echo "Doctests and booktests are NOT included."
	@echo "============================================================"
	@echo ""
	COVERAGE_FILE=$(UNIT_COV_DIR)/.coverage \
	$(PYTHON) -m coverage report -m

combine-coverage-local: ensure_artifacts  # Combine coverage files and build reports locally (NOT official)
	@echo "Combining coverage files from $(COV_DIR)/ into coverage-data/ and generating reports"
	@mkdir -p coverage-data && \
	rm -rf coverage-data/* && \
	# Prefer new artifact layout first
	find $(COV_DIR) -type f -name '.coverage*' -exec cp {} coverage-data/ \; 2>/dev/null || true; \
	find $(COV_DIR) -type f -name 'coverage.json' -exec cp {} coverage-data/ \; 2>/dev/null || true; \
	# Backwards-compat: if artifacts had nothing, try repo root
	if [ -z "$$(find coverage-data -type f \( -name '.coverage*' -o -name 'coverage.json' \) 2>/dev/null)" ]; then \
		echo "No coverage found under $(COV_DIR)/. Trying repo root (.coverage*, coverage.json) ..."; \
		cp -r .coverage* coverage.json coverage-data/ 2>/dev/null || true; \
	fi; \
	# Final check: must have something to combine
	if [ -z "$$(find coverage-data -type f -name '.coverage*' 2>/dev/null)" ]; then \
		echo "No coverage data found. Run tests first (e.g., make unittests / make doctests / make booktests_*)"; \
		exit 1; \
	fi; \
	$(PYTHON) scripts/combine_coverage.py --dir coverage-data --outdir coverage_html --keep

coverage_html: ensure_artifacts
	@mkdir -p $(UNIT_COV_DIR)/html
	@echo ""
	@echo "============================================================"
	@echo "GENERATING UNIT TEST COVERAGE HTML (OFFICIAL)"
	@echo "Output: $(UNIT_COV_DIR)/html/index.html"
	@echo "============================================================"
	@echo ""
	COVERAGE_FILE=$(UNIT_COV_DIR)/.coverage \
	$(PYTHON) -m coverage html -d $(UNIT_COV_DIR)/html

delcoverage:
	@rm -f .coverage coverage.json test/booktests/.coverage
	@rm -rf $(COV_DIR)
	@rm -rf .pytest_cache

##########################################################
# Make UML class diagrams
##########################################################
# Look up pyreverse alongside the selected Python only when building diagrams.
uml: parent_path := $(PATH)
uml: export PATH = $(dir $(shell command -v "$(PYTHON)")):$(parent_path)
uml:
	# UML Diagrams
	@command -v dot >/dev/null 2>&1 || { \
		echo "Install Graphviz and add 'dot' to PATH to build UML diagrams." >&2; exit 127; }
	#	Discrete Distributions
	@pyreverse -k qmcpy/discrete_distribution/ -o svg 1>/dev/null && mv classes.svg docs/api/umls/discrete_distribution_overview.svg
	#	Discrete Distribution Specific
	@pyreverse qmcpy/discrete_distribution/ -o svg 1>/dev/null && mv classes.svg docs/api/umls/discrete_distribution_specific.svg
	#	True Measure Overview
	@pyreverse -k qmcpy/true_measure/ -o svg 1>/dev/null && mv classes.svg docs/api/umls/true_measure_overview.svg
	#	True Measure Specific
	@pyreverse qmcpy/true_measure/ -o svg 1>/dev/null && mv classes.svg docs/api/umls/true_measure_specific.svg
	#	Integrand Overview
	@pyreverse -k qmcpy/integrand/ -o svg 1>/dev/null && mv classes.svg docs/api/umls/integrand_overview.svg
	#	Integrand Specific
	@pyreverse qmcpy/integrand/ -o svg 1>/dev/null && mv classes.svg docs/api/umls/integrand_specific.svg
	#	Stopping Criterion Overview
	@pyreverse -k qmcpy/stopping_criterion/ -o svg 1>/dev/null && mv classes.svg docs/api/umls/stopping_criterion_overview.svg
	#	Stopping Criterion Specific
	@pyreverse qmcpy/stopping_criterion/ -o svg 1>/dev/null && mv classes.svg docs/api/umls/stopping_criterion_specific.svg
	#	Kernel Overview
	@pyreverse -k qmcpy/kernel/ -o svg 1>/dev/null && mv classes.svg docs/api/umls/kernel_overview.svg
	#	Kernel Specific
	@pyreverse qmcpy/kernel/ -o svg 1>/dev/null && mv classes.svg docs/api/umls/kernel_specific.svg

##########################################################
# Documentation with `mkdocs`
#
# Run `mkdocs build -v` to debug. It generates HTML in the site/ folder.
# You can enter `open site/index.html` to open the local pages in a browser.
# (However, the search function may be slow.)
#
# Use `mkdocs serve` to run a local server. The webpages are stored in a temporary folder and will be deleted when the server is stopped.
##########################################################
# mkdocs is a `docs` extra, installed alongside $(PYTHON) in the qmcpy env.
# Prefer that colocated binary over a bare PATH lookup: an older `pip install
# --user` shim earlier on PATH (e.g. left over from a Python version bump
# that removed the interpreter its shebang points at) can shadow the correct
# one and fail with "bad interpreter" (exit 126) instead of a clean "not
# found". Mirror-image of check_pydoclint_dependency's PATH-first order,
# which instead assumes pydoclint may live in a separate, lighter test-only
# env rather than this one.
MKDOCS ?= $(shell test -x "$(dir $(PYTHON))mkdocs" && echo "$(dir $(PYTHON))mkdocs" || command -v mkdocs 2>/dev/null || echo mkdocs)

copydocs:  # mkdocs only looks for content in the docs/ folder, so we have to copy it there
	@# Retried: a Jupyter/VS Code kernel with a demos/*.ipynb notebook open can
	@# transiently recreate docs/demos/.ipynb_checkpoints between this rm's own
	@# scan and its rmdir, which fails as "Directory not empty" (ENOTEMPTY) even
	@# though nothing is really left moments later. Retrying a few times rides
	@# out that race instead of failing the whole build on it.
	@n=0; until rm -rf docs/paper docs/demos; do \
		n=$$((n + 1)); \
		[ "$$n" -ge 5 ] && exit 1; \
		sleep 0.2; \
	done
	@cp README.md docs/README.md
	@cp AGENTS.md docs/AGENTS.md
	@perl -0pi -e 's!\(docs/good_practices\.md\)!\(good_practices.md\)!g' docs/AGENTS.md
	@perl -0pi -e 's!\(docs/ai-assisted-contributions\.md\)!\(ai-assisted-contributions.md\)!g' docs/AGENTS.md
	@perl -0pi -e 's!\(docs/RELEASE\.md\)!\(RELEASE.md\)!g' docs/AGENTS.md
	@perl -0pi -e 's!\(docs/assets/pep8-badge\.svg\)!\(assets/pep8-badge.svg\)!g' docs/README.md
	@perl -0pi -e 's!\(docs/qmc-software\.md\)!\(qmc-software.md\)!g' docs/README.md
	@cp CONTRIBUTING.md docs/CONTRIBUTING.md
	@# Rewrite repo-root-relative link for the copied MkDocs page.
	@perl -0pi -e 's!\(docs/good_practices\.md\)!\(good_practices.md\)!g' docs/CONTRIBUTING.md
	@perl -0pi -e 's!\(docs/ai-assisted-contributions\.md\)!\(ai-assisted-contributions.md\)!g' docs/CONTRIBUTING.md
	@perl -0pi -e 's!\(docs/tests\.md\)!\(tests.md\)!g' docs/CONTRIBUTING.md
	@perl -0pi -e 's!\(test/README\.md(#[^)]*)?\)!\(tests.md$$1\)!g' docs/CONTRIBUTING.md
	@cp community.md docs/community.md
	@cp -r demos docs
	@find docs/demos -mindepth 2 -name README.md -delete
	@# Editor/kernel artifacts, not real demo content, and the same source of
	@# the ENOTEMPTY race this target's own rm -rf above retries around.
	@find docs/demos -name ".ipynb_checkpoints" -type d -exec rm -rf {} +
	@cp -r paper docs
	@rm -f docs/paper/README.md
	@./scripts/render_paper_for_mkdocs.sh
	@cp test/booktests/README.md docs/booktests.md
	@cp test/README.md docs/tests.md
	@$(PYTHON) scripts/make_qmc_software_page.py
	@mkdir -p docs/stats
	@cp stats/pypi_downloads.md docs/stats/pypi_downloads.md
	@cp docs/assets/logos/qmcpy_logo.png docs/apple-touch-icon.png
	@cp docs/assets/logos/qmcpy_logo.png docs/apple-touch-icon-precomposed.png
	@cp docs/assets/logos/qmcpy_logo.png docs/favicon.ico
	@cp QMCPy_Shared_Leadership.md docs/

runmkdocserve:
	@PORT=$${MKDOCS_PORT:-8000}; \
	while lsof -iTCP:$$PORT -sTCP:LISTEN >/dev/null 2>&1; do \
		PORT=$$((PORT+1)); \
	done; \
	echo "Starting mkdocs on http://127.0.0.1:$$PORT"; \
	NO_MKDOCS_2_WARNING=1 JUPYTER_PLATFORM_DIRS=1 $(MKDOCS) serve -a 127.0.0.1:$$PORT

doc: uml copydocs runmkdocserve

docnouml: copydocs runmkdocserve

check_links: uml copydocs  # internal links + anchors only; no network
	@NO_MKDOCS_2_WARNING=1 $(MKDOCS) build -q -d site
	@$(PYTHON) scripts/check_links.py site

check_links_external: uml copydocs  # also checks http/https links; slow and network-flaky, run locally
	@NO_MKDOCS_2_WARNING=1 $(MKDOCS) build -q -d site
	@$(PYTHON) scripts/check_links.py site --external

# The targets above check links inside the new site; these check the other
# direction: already-published URLs that would 404 after the next deploy.
check_removed_urls: copydocs  # fetches the deployed sitemap.xml; needs network
	@$(PYTHON) scripts/check_removed_urls.py

check_removed_urls_verify: copydocs  # also HTTP-checks every redirect target
	@$(PYTHON) scripts/check_removed_urls.py --verify-redirects

##########################################################
# PEP8
##########################################################
PYLINT ?= pylint
PYLINT_BASE ?= develop

check_pep8:
	@$(PYLINT) qmcpy --exit-zero --disable=R,C,E0401 --ignored-modules=qmctoolscl

check_pep8_changed:
	@set -e; \
	changed_files="$$( \
		{ \
			git diff --name-only --diff-filter=ACMR "$(PYLINT_BASE)...HEAD" -- '*.py'; \
			git diff --name-only --diff-filter=ACMR HEAD -- '*.py'; \
			git ls-files --others --exclude-standard -- '*.py'; \
		} | sort -u \
	)"; \
	if [ -z "$$changed_files" ]; then \
		echo "No changed Python files relative to $(PYLINT_BASE)."; \
	else \
		echo "Running pylint on changed Python files relative to $(PYLINT_BASE):"; \
		printf '%s\n' "$$changed_files"; \
		$(PYLINT) --disable=R,C,E0401 --ignored-modules=qmctoolscl $$changed_files; \
	fi

pep8: update_pep8_badge

update_pep8_badge:
	@mkdir -p $(LOG_DIR) docs/assets
	@make check_pep8 > $(LOG_DIR)/pylint.out
	@$(PYTHON) scripts/update_pep8_badge.py $(LOG_DIR)/pylint.out docs/assets/pep8-badge.json docs/assets/pep8-badge.svg


##########################################################
# Formatting
##########################################################

FORMAT_PATH ?= .
MARKDOWN_UNWRAP_PATH ?= $(FORMAT_PATH)

# Only an explicit `make format REFRESH=1` may execute notebooks.
ifneq ($(origin REFRESH),command line)
override REFRESH := 0
endif

RULE := ==========================================================================
RULE2 := $(subst =,-,$(RULE))

# `make format` rewrites files in place, then rebuilds the docs to check links.
# Each formatting step ends with one summary line:
#     <tool>: clean         (0/N files)   : nothing changed
#     <tool>: 3 changed     (3/N files)   : 3 files were rewritten
# Review the result with `git diff` before committing.
format:
	@echo "$(RULE)"
	@echo "make format: rewriting files in place, review with 'git diff' afterwards"
	@echo "$(RULE)"
	@echo
	@echo "> flatten_qmcpy_imports"
	@$(MAKE) flatten_qmcpy_imports
	@echo
	@echo "> markdown_unwrap"
	@$(MAKE) markdown-unwrap MARKDOWN_UNWRAP_PATH="$(MARKDOWN_UNWRAP_PATH)"
	@echo
	@echo "> trailing_whitespace"
	@$(MAKE) rm_trailing_whitespace FORMAT_PATH="$(FORMAT_PATH)"
	@echo
	@echo "> strip_notebook_execution_metadata"
	@$(MAKE) strip_notebook_execution_metadata
	@echo
	@echo "> harden_colab_notebook"
	@$(MAKE) harden_colab_notebook
	@echo
	@echo "> convert_asserts_changed"
	@$(MAKE) convert_asserts_changed
	@echo
	@echo "> add_docstring_arg_types_changed"
	@$(MAKE) add_docstring_arg_types_changed
	@echo
	@echo "> fix_ref_style"
	@$(MAKE) fix_ref_style
	@echo
	@echo "> fix_docstring_indent"
	@$(MAKE) fix_docstring_indent
	@echo
	@echo "> refresh_notebooks_changed"
	@$(MAKE) refresh_notebooks_changed RUN=$(if $(filter 1,$(REFRESH)),1,0)
	@echo
	@echo "> check_links"
	@$(MAKE) check_links
	@echo
	@echo "make format: done. Review changes with 'git diff'."
	@echo "$(RULE2)"
	@echo
	@# No third-party docstring reformatter here on purpose: format-docstring
	@# (tried on this codebase) strips Returns:/Yields: types under
	@# --include-return-and-yield-types=False and rewrites `**References:**` to
	@# `**References: **`. Wrapping/whitespace-only tools like docformatter are
	@# safe to add later if wanted; a full reflow pass is not.

# Read-only counterparts for the mechanical steps in make format.
check_format:
	@echo "$(RULE)"
	@echo "make check_format: verifying formatting without editing the tree"
	@echo "$(RULE)"
	@$(PYTHON) scripts/flatten_qmcpy_imports.py --check
	@$(PYTHON) scripts/unwrap_markdown.py --check "$(MARKDOWN_UNWRAP_PATH)"
	@$(PYTHON) scripts/remove_trailing_whitespace.py --check "$(FORMAT_PATH)"
	@$(PYTHON) scripts/strip_notebook_execution_metadata.py --check "$(FORMAT_PATH)"
	@$(MAKE) check_colab_notebooks
	@$(MAKE) check_asserts_changed
	@$(MAKE) check_docstring_arg_types_changed
	@$(MAKE) check_docstring_indent_changed STRICT=--strict

# `make check` is read-only. Each step ends with a summary line:
#     <tool>: clean         (0/N files)   : nothing to fix
#     <tool>: 2 problem(s)  (2/N files)   : 2 files need attention
# Same conventions as alltests.yml's "Check test-suite conventions" step. It
# stops at the first step that fails; fix that step and rerun.
check: export PYTHONDONTWRITEBYTECODE = 1
check:
	@echo "$(RULE)"
	@echo "make check: read-only checks"
	@echo "$(RULE)"
	@echo
	@echo "> check_test_style"
	@$(MAKE) check_test_style
	@echo
	@echo "> check_docstring_changed"
	@$(MAKE) check_docstring_changed
	@echo
	@echo "> check_ref_style_changed"
	@$(MAKE) check_ref_style_changed
	@echo
	@echo "> check_notebook_execution_changed"
	@$(MAKE) check_notebook_execution_changed #STRICT=--strict
	@echo
	@echo "> check_demo_references"
	@$(MAKE) check_demo_references
	@echo
	@echo "> check_latex_math"
	@$(MAKE) check_latex_math
	@echo
	@echo "> check_docstring_indent"
	@$(MAKE) check_docstring_indent
	@echo
	@echo "> check_baseline"
	@$(MAKE) check_baseline
	@echo
	@echo "> check_asserts_changed"
	@$(MAKE) check_asserts_changed
	@echo
	@echo "make check: done. STRICT=--strict enforces notebook execution and citation checks."
	@echo "Unused references and check_demo_references reminders remain advisory."
	@echo "$(RULE2)"
	@echo
	@# check_links_external deliberately NOT included: its own comment already
	@# says "slow and network-flaky, run locally", not something `check`
	@# should depend on. check_pep8_changed also deliberately excluded: 664
	@# existing violations in currently-changed files would break `check`
	@# immediately (same shape as F9/F10's docstring backlog; would need the
	@# check_baseline ratchet, not a hard gate, if added later).

flatten_qmcpy_imports:
	@$(PYTHON) scripts/flatten_qmcpy_imports.py

markdown-unwrap:
	@$(PYTHON) scripts/unwrap_markdown.py "$(MARKDOWN_UNWRAP_PATH)"

rm_trailing_whitespace:
	@$(PYTHON) scripts/remove_trailing_whitespace.py "$(FORMAT_PATH)"

strip_notebook_execution_metadata:
	@$(PYTHON) scripts/strip_notebook_execution_metadata.py "$(FORMAT_PATH)"

##########################################################
# Prepush: the subset of `make check` that's safe to enforce
##########################################################

# `make check`'s own checks are whole-repo and informational on purpose:
# e.g. check_ref_style's citation-key matching currently flags findings in
# dozens of pre-existing files nobody's touching, so making that strict
# repo-wide would block every future push regardless of what changed. This
# instead runs read-only formatting checks and the two strict checks that
# catch incomplete notebook runs and undefined citations in changed files.
# Unused references remain warnings. The hook supplies the
# outgoing comparison base. `make check` then gives whole-repo feedback.
# Static checks run first (seconds) so a doc mistake fails fast before paying
# for the slower test suite below.
prepush:
	@$(MAKE) check_format
	@echo
	@echo "$(RULE)"
	@echo "make prepush: enforcing on changed notebooks and references"
	@echo "$(RULE)"
	@$(MAKE) check_notebook_execution_changed STRICT=--strict
	@$(MAKE) check_ref_style_changed STRICT=--strict
	@$(MAKE) check
	@$(MAKE) tests_fast
	@echo
	@echo "make prepush: done, nothing blocking found. Safe to push."
