import unittest

import numpy as np

from stylebench.analysis.repository_bootstrap import RepositoryBootstrap


class RepositoryBootstrapTest(unittest.TestCase):
    def test_repository_weight_is_independent_of_file_count(self):
        groups = [np.zeros((1, 1)), np.ones((8, 1))]
        bootstrap = RepositoryBootstrap()
        full = bootstrap(groups)
        np.testing.assert_array_equal(full, [[.5, 0., 1.]])
        np.testing.assert_array_equal(bootstrap(groups, resample_repositories=False), [[.5, .5, .5]])

    def test_metrics_stay_paired_in_both_draws(self):
        first = np.arange(6).reshape(3, 2).astype(float)
        second = first + 10
        for resample in (False, True):
            groups = [np.column_stack((x, x[:, 1] - x[:, 0])) for x in (first, second)]
            result = RepositoryBootstrap(200)(groups, resample_repositories=resample)
            np.testing.assert_array_equal(result[2], [1., 1., 1.])

    def test_empty_repository_cannot_disappear_from_denominator(self):
        with self.assertRaises(ValueError):
            RepositoryBootstrap()([np.empty((0, 1))])
