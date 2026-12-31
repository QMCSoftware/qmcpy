"""Regression tests for the compiled and fallback MPMC radius graphs."""

import os
import unittest
from unittest.mock import patch

import pytest

_REQUIRE_COMPILED = os.environ.get("MPMC_REQUIRE_COMPILED") == "1"
_RADIUS = 0.35
_BATCH_SIZE = 40

if _REQUIRE_COMPILED:
    import torch
else:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")

from qmcpy.discrete_distribution.mpmc import models


def _dense_batches():
    # Exact binary fractions make equidistant neighbors reproducible. Both
    # batches occupy the same interval, so cross-batch edges are incorrect.
    points = torch.arange(_BATCH_SIZE, dtype=torch.float64)[:, None] / 128
    return points.repeat(2, 1), torch.arange(2).repeat_interleave(_BATCH_SIZE)


def _sparse_batches():
    points = torch.tensor([[0.0], [0.125], [0.25], [0.75]]).repeat(2, 1)
    return points, torch.arange(2).repeat_interleave(4)


def _edges(edge_index):
    return set(map(tuple, edge_index.t().tolist()))


class TestMPMCRadiusGraph(unittest.TestCase):
    def test_compiled_call_passes_the_neighbor_limit(self):
        points, batch = _sparse_batches()
        expected = torch.tensor([[0], [1]])
        with patch.object(models, "_tg_radius_graph", return_value=expected) as compiled:
            actual = models.radius_graph(points, _RADIUS, batch=batch, loop=True)
        compiled.assert_called_once_with(
            points, r=_RADIUS, batch=batch, loop=True, max_num_neighbors=32
        )
        self.assertIs(actual, expected)

    def test_fallback_caps_nearest_sources_per_target(self):
        points, batch = _dense_batches()
        with patch.object(models, "_tg_radius_graph", None), patch.object(
            models, "_RADIUS_SEARCH_BLOCK_SIZE", 17
        ):
            for loop in (False, True):
                with self.subTest(loop=loop):
                    edges = models.radius_graph(points, _RADIUS, batch=batch, loop=loop)
                    expected = set()
                    for target in range(len(points)):
                        begin = target // _BATCH_SIZE * _BATCH_SIZE
                        sources = range(begin, begin + _BATCH_SIZE)
                        neighbors = sorted(
                            (source for source in sources if loop or source != target),
                            key=lambda source: (abs(source - target), source),
                        )[:32]
                        expected.update((source, target) for source in neighbors)
                    self.assertEqual(edges.shape, (2, 32 * len(points)))
                    self.assertEqual(_edges(edges), expected)

    def test_fallback_keeps_self_edges_for_coincident_points(self):
        points = torch.zeros((_BATCH_SIZE, 2))
        with patch.object(models, "_tg_radius_graph", None):
            edges = models.radius_graph(points, _RADIUS, loop=True)
        source, target = edges
        self.assertTrue(torch.all(torch.bincount(target) == 32).item())
        self.assertEqual(set(source[source == target].tolist()), set(range(len(points))))

    def test_missing_compiled_operator_uses_fallback(self):
        points, batch = _sparse_batches()
        with patch.object(
            models, "_tg_radius_graph", side_effect=RuntimeError("No such operator pyg::radius")
        ):
            edges = models.radius_graph(points, _RADIUS, batch=batch, loop=False)
        with patch.object(models, "_tg_radius_graph", None):
            expected = models.radius_graph(points, _RADIUS, batch=batch, loop=False)
        self.assertEqual(_edges(edges), _edges(expected))

    def test_real_compiled_cap_and_sparse_fallback_parity(self):
        compiled = models._tg_radius_graph
        if compiled is None:
            self._compiled_unavailable()

        results = []

        def tracked_compiled(*args, **kwargs):
            edges = compiled(*args, **kwargs)
            results.append(edges)
            return edges

        points, batch = _dense_batches()
        sparse_points, sparse_batch = _sparse_batches()
        sparse_radius = 0.25
        with patch.object(models, "_tg_radius_graph", tracked_compiled):
            edges = models.radius_graph(points, _RADIUS, batch=batch, loop=True)
            sparse_edges = models.radius_graph(
                sparse_points, sparse_radius, batch=sparse_batch, loop=True
            )
        if not results:
            self._compiled_unavailable()
        self.assertEqual(len(results), 2)
        self.assertIs(edges, results[0])
        self.assertIs(sparse_edges, results[1])
        source, target = edges
        self.assertTrue(torch.all(batch[source] == batch[target]).item())
        self.assertTrue(torch.all(torch.bincount(target, minlength=len(points)) == 32).item())

        with patch.object(models, "_tg_radius_graph", None):
            fallback = models.radius_graph(
                sparse_points, sparse_radius, batch=sparse_batch, loop=True
            )
        self.assertEqual(_edges(sparse_edges), _edges(fallback))
        self.assertNotIn((0, 2), _edges(fallback))  # Exactly on the radius.

    def _compiled_unavailable(self):
        message = "PyG compiled radius operator unavailable on this runner"
        if _REQUIRE_COMPILED:
            self.fail(message)
        self.skipTest(message)
