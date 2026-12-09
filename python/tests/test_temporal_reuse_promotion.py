import os
import unittest

import MeshFEM
import numpy as np
import scipy.sparse as sp
import sparse_matrices as sm


class TemporalReusePromotionTests(unittest.TestCase):
    def test_growth_thresholds(self):
        f = sm.CholeskyFactorizer(sm.CholeskyProvider.CatamariNesdisReuse)
        self.assertEqual(f.temporalReuseMaxSeparatorGrowth, 1.10)
        self.assertEqual(f.temporalReuseMaxWorkGrowth, 1.25)
        for name in ('temporalReuseMaxSeparatorGrowth', 'temporalReuseMaxWorkGrowth'):
            with self.subTest(property=name):
                setattr(f, name, 1.5)
                for invalid in (0.5, float('inf'), float('nan')):
                    with self.assertRaises(ValueError):
                        setattr(f, name, invalid)
                self.assertEqual(getattr(f, name), 1.5)
                setattr(f, name, 0)
                self.assertEqual(getattr(f, name), 0)

    def test_failed_analysis_restarts_work_history(self):
        a = sm.SuiteSparseMatrix.fromSciPy(sp.eye(24, format='csc')).toSymmetryMode(sm.SymmetryMode.UPPER_TRIANGLE)
        f = sm.CholeskyFactorizer(sm.CholeskyProvider.CatamariNesdisReuse)
        f.temporalReuseMaxWorkGrowth = 1.25
        f.factorizeSymbolic(a)
        f.factorizeSymbolic(a)
        self.assertFalse(f.temporalReuseStatistics['full_rebuild'])
        saved = os.environ.get('CHOLMOD_NESDIS_NUM_THREADS')
        try:
            os.environ['CHOLMOD_NESDIS_NUM_THREADS'] = 'invalid'
            with self.assertRaises(RuntimeError):
                f.factorizeSymbolic(a)
        finally:
            if saved is None:
                os.environ.pop('CHOLMOD_NESDIS_NUM_THREADS', None)
            else:
                os.environ['CHOLMOD_NESDIS_NUM_THREADS'] = saved
        f.factorizeSymbolic(a)
        self.assertTrue(f.temporalReuseStatistics['full_rebuild'])
        self.assertFalse(f.temporalReuseStatistics['work_rebuild'])
        self.assertEqual(f.temporalReuseStatistics['work_growth'], 1)

    def test_promotion_and_configuration(self):
        side = 32
        n = side * side
        edges = [(v, v + 1) for v in range(n) if v % side + 1 < side]
        edges += [(v, v + side) for v in range(n - side)]

        def matrix(extra=()):
            pairs = edges + list(extra)
            row, col = zip(*pairs)
            a = sp.coo_matrix((-np.ones(len(pairs)), (row, col)), shape=(n, n)).tocsc()
            a = a + a.T + 10 * sp.eye(n, format='csc')
            h = sm.SuiteSparseMatrix.fromSciPy(sp.triu(a, format='csc')).toSymmetryMode(sm.SymmetryMode.UPPER_TRIANGLE)
            return a, h

        for single in [False, True]:
            with self.subTest(singlePrecision=single):
                f = sm.CholeskyFactorizer(sm.CholeskyProvider.CatamariNesdisReuse, singlePrecision=single)
                self.assertEqual(f.temporalReusePromotionDepth, 0)
                f.temporalReusePromotionDepth = -1
                a, h = matrix()
                f.factorizeSymbolic(h)
                parent = np.asarray(f.ndOrdering.CParent)
                member = np.asarray(f.ndOrdering.CMember)
                roots = np.flatnonzero(parent == -1)
                self.assertEqual(len(roots), 1)
                children = np.flatnonzero(parent == roots[0])
                self.assertGreaterEqual(len(children), 2)
                vertices = [np.flatnonzero(member == c) for c in children[:2]]
                self.assertTrue(all(len(v) > 1 for v in vertices))
                u, v = (int(vs[0]) for vs in vertices)
                self.assertEqual(a[u, v], 0)
                a, h = matrix([(u, v)])
                f.factorizeSymbolic(h)
                self.assertFalse(f.temporalReuseStatistics['full_rebuild'])
                self.assertEqual(f.temporalReuseStatistics['promoted_vertices'], 1)
                self.assertEqual(f.temporalReuseStatistics['repartitioned_vertices'], 0)
                f.factorizeNumeric(h)
                expected = np.linspace(-1, 1, n)
                np.testing.assert_allclose(f.solve(a @ expected), expected, rtol=1e-5, atol=1e-6 if single else 1e-12)
                f.temporalReusePromotionDepth = -1
                f.factorizeSymbolic(h)
                self.assertFalse(f.temporalReuseStatistics['full_rebuild'])
                self.assertEqual(f.temporalReuseStatistics['promoted_vertices'], 0)
                with self.assertRaises(ValueError):
                    f.temporalReusePromotionDepth = -2
                self.assertEqual(f.temporalReusePromotionDepth, -1)
                f.temporalReusePromotionDepth = 0
                f.factorizeSymbolic(h)
                self.assertTrue(f.temporalReuseStatistics['full_rebuild'])
                f.temporalReusePromotionDepth = 3
                f.temporalReusePeriod = 0
                f.factorizeSymbolic(h)
                self.assertEqual(f.temporalReuseStatistics['graph_vertices'], 0)


if __name__ == '__main__':
    unittest.main()
