import pytest
import numpy as np
from src.stats.statistics import GaltonStats


def test_stats_empty():
    centers = [-10, -5, 0, 5, 10]
    stats = GaltonStats(centers, bin_width=5.0, num_rows=4)
    res = stats.compute([0, 0, 0, 0, 0])
    assert res["total_N"] == 0
    assert res["mean"] == 0.0
    assert res["p_value"] == 1.0


def test_stats_symmetric_distribution():
    centers = [-10, -5, 0, 5, 10]
    stats = GaltonStats(centers, bin_width=5.0, num_rows=4)
    res = stats.compute([5, 20, 50, 20, 5])
    assert res["total_N"] == 100
    assert abs(res["mean"] - 0.0) < 1e-5
    assert abs(res["skewness"] - 0.0) < 1e-4
    assert len(res["binomial_counts"]) == 5
    assert res["p_value"] > 0.0
