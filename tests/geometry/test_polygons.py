import unittest
from unittest import mock

import cv2
import numpy as np

from solarpanel.geometry import polygons

PARAMS = {k: v for k, v in polygons.MASK_REFINEMENT_PARAMS['EO'].items() if k != 'T'}


def scene(width=120, height=80, box=(20, 10, 100, 70)):
    mask = np.zeros((height, width), bool)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = True
    return mask


def rectangle(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class ToolkitTests(unittest.TestCase):
    def test_offset_convex_moves_edges_outward_for_both_orientations(self):
        square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
        for polygon in (square, square[::-1]):
            grown = polygons.offset_convex(polygon, 1.0)
            self.assertTrue(np.allclose(grown.min(0), [-1, -1]) and np.allclose(grown.max(0), [11, 11]))

    def test_small_polygon_correction_respects_size_limit(self):
        small = [[0, 0], [10, 0], [10, 8], [0, 8]]
        large = [[0, 0], [60, 0], [60, 40], [0, 40]]
        self.assertEqual(polygons.correct_small_polygon(large, 20, 0.5), large)
        corrected = np.asarray(polygons.correct_small_polygon(small, 20, 0.5))
        self.assertLess(corrected[:, 0].min(), 0)

    def test_points_in_polygon_is_even_odd_for_either_orientation(self):
        l_shape = np.array([[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]], float)
        points = np.array([[2, 2], [8, 2], [2, 8], [8, 8], [11, 2]], float)
        for polygon in (l_shape, l_shape[::-1]):
            self.assertEqual(polygons.points_in_polygon(points, polygon).tolist(), [True, True, True, False, False])


class QuadFitTests(unittest.TestCase):
    def test_stair_stepped_rotated_rectangle_recovers_corners(self):
        mask = np.zeros((200, 200), np.uint8)
        box = cv2.boxPoints(((100.0, 100.0), (60.0, 100.0), 7.0))
        cv2.fillPoly(mask, [np.round(box).astype(np.int32)], 1)
        contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                      key=cv2.contourArea).reshape(-1, 2)
        quad = polygons.quad_fit(contour.astype(float))
        self.assertIsNotNone(quad)
        self.assertEqual(len(quad), 4)
        distances = [min(np.linalg.norm(box - q, axis=1)) for q in quad]
        self.assertLess(max(distances), 1.5)

    def test_module_polygon_is_the_pixel_edge_of_the_quadrilateral_fit(self):
        points = [[10.0, 10.0], [50.0, 10.0], [50.0, 80.0], [10.0, 80.0]]
        quad = polygons.quad_fit(points)
        self.assertIsNotNone(quad)
        self.assertEqual(polygons.module_polygon(points),
                         polygons.pixel_edge(quad.tolist(), polygons.PIXEL_EDGE_OFFSET))

    def test_non_quadrilateral_shape_falls_back(self):
        triangle_like = [[0.0, 0.0], [100.0, 0.0], [50.0, 80.0], [49.0, 80.0]]
        self.assertIsNone(polygons.quad_fit(triangle_like))


class MaskRefinementTests(unittest.TestCase):
    def test_parameters_cover_both_modalities(self):
        self.assertEqual(set(polygons.MASK_REFINEMENT_PARAMS), {'EO', 'IR'})

    def test_polygon_reaching_into_black_is_clipped_on_every_outer_edge(self):
        quad = [[17, 7], [103, 7], [103, 73], [17, 73]]
        out = np.asarray(polygons.mask_refine(quad, scene(), **PARAMS))
        # each edge lands midway between its last non-black and first black sample, then 0.25 px inward (bias)
        self.assertTrue(np.allclose(out.min(0), [20.125, 10.125], atol=1e-6))
        self.assertTrue(np.allclose(out.max(0), [99.625, 69.625], atol=1e-6))

    def test_polygon_stopping_short_is_extended_to_the_boundary(self):
        quad = [[22, 12], [98, 12], [98, 68], [22, 68]]
        out = np.asarray(polygons.mask_refine(quad, scene(), **PARAMS))
        self.assertLess(out[:, 0].min(), 21)
        self.assertGreater(out[:, 0].max(), 99)

    def test_inner_edges_facing_other_modules_stay_unchanged(self):
        mask = scene(box=(20, 10, 120, 70))
        # right edge at x = 118: its rays (+-5 px) run past the image border at x = 120, so none is valid
        quad = [[17, 7], [118, 7], [118, 73], [17, 73]]
        out = np.asarray(polygons.mask_refine(quad, mask, **PARAMS))
        self.assertTrue(np.allclose(out[[1, 2], 0], 118.0))
        self.assertTrue(np.allclose(out[[0, 3], 0], 20.125, atol=1e-6))
        self.assertTrue(np.allclose(out[[0, 1], 1], 10.125, atol=1e-6))

    def test_polygons_without_four_vertices_are_untouched(self):
        mask = scene()
        for polygon in ([[17, 7], [103, 7], [60, 73]], [[17, 7], [103, 7], [103, 73], [60, 76], [17, 73]]):
            self.assertIsNone(polygons.mask_refine(polygon, mask, **PARAMS))

    def test_already_exact_or_fully_black_context_changes_nothing_harmful(self):
        self.assertIsNone(polygons.mask_refine([[17, 7], [103, 7], [103, 73], [17, 73]],
                                               np.zeros((80, 120), bool), **PARAMS))
        self.assertIsNone(polygons.mask_refine([[30, 20], [90, 20], [90, 60], [30, 60]],
                                               np.ones((80, 120), bool), **PARAMS))

    def test_outer_edge_test_is_the_one_mask_refine_uses(self):
        mask = scene(box=(20, 10, 120, 70))
        quad = np.array([[17, 7], [118, 7], [118, 73], [17, 73]], float)
        outer = [polygons.is_outer_edge(quad, i, mask, d=PARAMS['d'], w=PARAMS['w'], theta=PARAMS['theta'])
                 for i in range(4)]
        self.assertEqual(outer, [True, False, True, True])
        refined = np.asarray(polygons.mask_refine(quad, mask, **PARAMS))
        shifts = []
        for i in range(4):
            _, _, _, n, _ = polygons.edge_frame(quad, i)
            shifts.append(float(n @ ((refined[i] + refined[(i + 1) % 4]) / 2
                                    - (quad[i] + quad[(i + 1) % 4]) / 2)))
        self.assertEqual([abs(s) > 1e-6 for s in shifts], outer)

    def test_edge_frame_normal_points_away_from_the_polygon_for_either_orientation(self):
        square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
        for polygon in (square, square[::-1].copy()):
            for i in range(4):
                a, b, t, n, length = polygons.edge_frame(polygon, i)
                self.assertAlmostEqual(length, 10.0)
                self.assertAlmostEqual(float(t @ n), 0.0)
                self.assertGreater(float(n @ ((a + b) / 2 - polygon.mean(0))), 0.0)


class StartQuadrilateralTests(unittest.TestCase):
    SIZE = (200, 100)

    def test_a_convex_quadrilateral_is_its_own_start(self):
        quad, kind = polygons.start_quadrilateral(rectangle(20.0, 10.0, 100.0, 90.0), self.SIZE, 'EO')
        self.assertEqual(kind, 'quad')
        self.assertTrue(np.array_equal(quad, np.array(rectangle(20.0, 10.0, 100.0, 90.0))))

    def test_polygons_the_head_cannot_use_keep_the_baseline(self):
        pentagon = [[100, 10], [150, 10], [180, 50], [150, 90], [100, 90]]
        concave = [[100, 10], [180, 10], [140, 40], [100, 90]]
        bow_tie = [[100, 10], [180, 90], [180, 10], [100, 90]]
        touching = rectangle(0.5, 10.0, 100.0, 90.0)
        far_edge = rectangle(20.0, 10.0, 100.0, 99.5)  # y = 99.5: within BORDER_MARGIN of the bottom (height 100)
        thin = rectangle(20.0, 10.0, 100.0, 13.9)
        for modality in ('EO', 'IR'):
            for polygon in (concave, bow_tie, touching, far_edge, thin, [[1, 1], [20, 1]]):
                self.assertEqual(polygons.start_quadrilateral(polygon, self.SIZE, modality), (None, None), polygon)
        self.assertEqual(polygons.start_quadrilateral(pentagon, self.SIZE, 'EO'), (None, None))

    def test_ir_small_module_hulls_start_from_their_quadrilateral(self):
        rng = np.random.default_rng(3)
        corners = np.array(rectangle(60.0, 30.0, 90.0, 44.0))
        octagon = []
        for i in range(4):  # convex octagon: the rectangle with every corner cut 1 px along both edges
            a, b, c = corners[i - 1], corners[i], corners[(i + 1) % 4]
            octagon += [b + (a - b) / np.linalg.norm(a - b), b + (c - b) / np.linalg.norm(c - b)]
        quad, kind = polygons.start_quadrilateral(np.asarray(octagon) + rng.normal(0, 0.01, (8, 2)), self.SIZE, 'IR')
        self.assertEqual(kind, 'derived')
        self.assertTrue(np.allclose(np.sort(quad, axis=0), np.sort(corners, axis=0), atol=1.5))
        self.assertEqual(polygons.start_quadrilateral(octagon, self.SIZE, 'EO'), (None, None))


class SnapTests(unittest.TestCase):
    MASK = np.zeros((120, 200), bool)
    MASK[20:100, 40:160] = True
    HEXAGON = [[38.5, 24], [43, 18.5], [51, 18.5], [55, 22], [55, 34], [38.5, 34]]  # over the mask's top-left corner

    @staticmethod
    def rounded(points, size):
        return polygons.output_ring(points, size)

    def test_small_convex_polygon_becomes_a_snapped_quadrilateral(self):
        out, status = polygons.snap_small_module(self.HEXAGON, self.MASK, (200, 120), self.rounded)
        self.assertEqual(status, 'snapped')
        self.assertEqual(len(out), 4)
        out = np.asarray(out)
        # the leftmost vertex lands on the mask boundary, which IR points (grid offset d = 0.25) reach at x = 40 - d
        self.assertAlmostEqual(out[:, 0].min(), 40 - 0.25 + 0.0, delta=0.6)

    def test_quadrilaterals_concave_and_border_polygons_keep_their_geometry(self):
        quad = [[50, 30], [70, 30], [70, 50], [50, 50]]
        concave = [[50, 30], [70, 30], [60, 40], [70, 50], [50, 50], [55, 40]]
        border = [[0.2, 30], [10, 28], [20, 30], [20, 50], [0.2, 50]]
        for polygon in (quad, concave, border):
            self.assertEqual(polygons.snap_small_module(polygon, self.MASK, (200, 120), self.rounded),
                             (None, 'not_small_polygon'))

    def test_failed_mask_refinement_keeps_the_start_quadrilateral(self):
        inner = [[80, 50], [86, 47], [92, 50], [92, 58], [80, 58]]  # far inside the non-black region: no outer edge
        out, status = polygons.snap_small_module(inner, self.MASK, (200, 120), self.rounded)
        self.assertEqual(status, 'quadrilateral')
        self.assertEqual(len(out), 4)

    def test_fallback_to_minimum_area_rectangle_when_quad_fit_fails(self):
        # quad_fit rejects this pentagon: its fitted quadrilateral has IoU 0.88 < 0.9 with it
        pentagon = [[80, 50], [86, 46], [92, 50], [90, 58], [82, 58]]
        out, status = polygons.snap_small_module(pentagon, self.MASK, (200, 120), self.rounded)
        self.assertIn(status, ('quadrilateral', 'snapped'))
        self.assertEqual(len(out), 4)


def rotated_rectangle(centre, long_side, short_side, degrees):
    corners = cv2.boxPoints(((float(centre[0]), float(centre[1])), (float(long_side), float(short_side)),
                             float(degrees)))
    return [[float(x), float(y)] for x, y in corners]


class ShortSideTests(unittest.TestCase):
    def test_short_side_is_the_minimum_area_rectangle_and_ignores_rotation(self):
        for degrees in (0, 17, 45, 80):
            self.assertAlmostEqual(polygons.module_short_side(rotated_rectangle((300, 200), 220, 100, degrees)),
                                   100.0, delta=0.5)

    def test_degenerate_polygons_have_no_short_side(self):
        self.assertEqual(polygons.module_short_side([[1, 1], [2, 2]]), 0.0)
        self.assertEqual(polygons.module_short_side([[1, 1], [2, 2], [3, 3]]), 0.0)


class ClipTests(unittest.TestCase):
    def test_the_overlap_of_two_squares_is_their_intersection_for_both_orientations(self):
        a = np.array(rectangle(0, 0, 10, 10), float)
        b = np.array(rectangle(5, 5, 15, 15), float)
        for convex in (b, b[::-1]):
            self.assertAlmostEqual(polygons.shoelace_area(polygons.clip_convex(a, convex)), 25.0)

    def test_disjoint_polygons_clip_to_nothing(self):
        out = polygons.clip_convex(np.array(rectangle(0, 0, 4, 4), float),
                                   np.array(rectangle(10, 10, 14, 14), float))
        self.assertEqual(out.shape, (0, 2))


class OutputPolygonTests(unittest.TestCase):
    SELECTION = dict(offset_distance=1.0, offset_size=20)

    def test_a_small_module_gets_the_boundary_correction(self):
        points = rectangle(10, 10, 16, 16)
        out = polygons.output_polygon(dict(points=points, image_path='x.jpg'), self.SELECTION)
        self.assertEqual(out, polygons.correct_small_polygon(points, 20, 1.0))

    def test_a_large_module_gets_the_quadrilateral_fit_and_the_pixel_edge(self):
        points = rectangle(10, 10, 60, 60)
        with mock.patch.object(polygons, 'image_size', return_value=(100, 100)):
            out = polygons.output_polygon(dict(points=points, image_path='x.jpg'), self.SELECTION)
        self.assertEqual(out, polygons.module_polygon(points, (100, 100)))

    def test_without_an_offset_distance_the_correction_is_off(self):
        points = rectangle(10, 10, 16, 16)
        with mock.patch.object(polygons, 'image_size', return_value=(100, 100)):
            out = polygons.output_polygon(dict(points=points, image_path='x.jpg'),
                                          dict(offset_distance=0, offset_size=20))
        self.assertEqual(out, polygons.module_polygon(points, (100, 100)))


SQUARE = [[10, 10], [30, 10], [30, 30], [10, 30]]


def shifted(dx, points=SQUARE):
    return [[x + dx, y] for x, y in points]


class PolygonNmsTests(unittest.TestCase):
    def test_lower_score_duplicate_is_removed(self):
        kept, removed = polygons.keep_indices([SQUARE, shifted(2)], ['solar_panel'] * 2, [0.4, 0.9])
        self.assertEqual((kept, removed), ([1], [0]))

    def test_threshold_is_strict_and_disjoint_polygons_stay(self):
        # squares of side 20 shifted by d px have IoU (20 - d) / (20 + d): 0.538 at d = 6, 0.481 at d = 7
        a = SQUARE
        self.assertEqual(polygons.keep_indices([a, shifted(6)], ['solar_panel'] * 2, [0.9, 0.5])[1], [1])
        self.assertEqual(polygons.keep_indices([a, shifted(7)], ['solar_panel'] * 2, [0.9, 0.5])[1], [])
        self.assertEqual(polygons.keep_indices([a, shifted(40)], ['solar_panel'] * 2, [0.9, 0.5])[1], [])

    def test_class_aware(self):
        kept, removed = polygons.keep_indices([SQUARE, shifted(1)], ['solar_panel', 'crack'], [0.9, 0.5])
        self.assertEqual((kept, removed), ([0, 1], []))

    def test_equal_scores_prefer_larger_area_then_detector_order(self):
        big = [[10, 10], [32, 10], [32, 32], [10, 32]]
        self.assertEqual(polygons.keep_indices([SQUARE, big], ['solar_panel'] * 2, [0.7, 0.7]), ([1], [0]))
        self.assertEqual(polygons.keep_indices([big, SQUARE], ['solar_panel'] * 2, [0.7, 0.7]), ([0], [1]))
        self.assertEqual(polygons.keep_indices([SQUARE, shifted(1)], ['solar_panel'] * 2, [0.7, 0.7]), ([0], [1]))
        self.assertEqual(polygons.keep_indices([shifted(1), SQUARE], ['solar_panel'] * 2, [0.7, 0.7]), ([0], [1]))

    def test_suppression_is_against_kept_polygons_only(self):
        # IoU 0.67 at a 4 px shift and 0.43 at 8 px: polygon 2 overlaps only the removed polygon 1 enough
        polys = [SQUARE, shifted(4), shifted(8)]
        self.assertEqual(polygons.keep_indices(polys, ['solar_panel'] * 3, [0.9, 0.8, 0.7]), ([0, 2], [1]))

    def test_self_touching_ring_has_even_odd_area(self):
        bow = [[0, 0], [10, 10], [10, 0], [0, 10]]  # two triangles of area 25 crossing at (5, 5); signed area 0
        self.assertAlmostEqual(polygons.Ring(bow).area, 50.0, places=9)
        self.assertAlmostEqual(polygons.intersection_area(polygons.Ring(bow), polygons.Ring(bow)), 50.0, places=9)


if __name__ == '__main__':
    unittest.main()
