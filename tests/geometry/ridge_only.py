"""Stand-in for the edge CNN in tests that build submissions without trained networks: inner edges use the ridge."""
from unittest import mock

from solarpanel.geometry import inner_edges


def ridge_ends(path, modality, report=None):
    # returns None, so refine_image uses the ridge, but creates the edge_cnn entry that refine.image_objects updates
    if report is not None:
        report.setdefault('edge_cnn', {}).setdefault(
            inner_edges.stratum(modality, path), inner_edges.new_tally())


def patches() -> list:
    return [mock.patch.object(inner_edges, 'ends_for', side_effect=ridge_ends),
            mock.patch.object(inner_edges, 'activate')]
