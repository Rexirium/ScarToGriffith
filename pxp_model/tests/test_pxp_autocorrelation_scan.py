"""Checks: python -m unittest pxp_model.tests.test_pxp_autocorrelation_scan"""

from concurrent.futures import Future
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .. import pxp_autocorrelation as correlation
from .. import pxp_autocorrelation_scan as scan
from .test_pxp_autocorrelation import full_matrices


class BothTimeDomainsTest(unittest.TestCase):
    def test_time_grid_normalization_and_edge_cases(self):
        temperatures = [0., .5, 2., np.inf]
        times = np.array([4., 0., 2., 4.])
        _, actual = correlation.prepare_time_grid(temperatures, times, True)
        np.testing.assert_array_equal(actual, [[4., 1., .25, 0.], [0., 0., 0., 0.],
                                               [2., .5, .125, 0.], [4., 1., .25, 0.]])
        np.testing.assert_array_equal(times, [4., 0., 2., 4.])
        _, rescaled = correlation.prepare_time_grid(temperatures, times * 100, True)
        np.testing.assert_array_equal(actual[:, 1:], rescaled[:, 1:])
        np.testing.assert_array_equal(rescaled[:, 0], times * 100)
        _, real = correlation.prepare_time_grid(temperatures, times, False)
        np.testing.assert_array_equal(real, times)
        _, zeros = correlation.prepare_time_grid(temperatures, [0., 0.], True)
        np.testing.assert_array_equal(zeros, np.zeros((2, 4)))
        _, singleton = correlation.prepare_time_grid(temperatures, [4.], True)
        np.testing.assert_array_equal(singleton, [[4., 1., .25, 0.]])
        # Avoid overflowing 2*T or 1/T when the final half-interval is finite.
        extremes = np.array([np.finfo(float).max, np.finfo(float).tiny / 4])
        _, endpoints = correlation.prepare_time_grid(extremes, [0., 1.], True)
        np.testing.assert_array_equal(endpoints, [np.zeros(2), 0.5 / extremes])
        _, ground = correlation.prepare_time_grid([0.], [-1., 0.], True)
        np.testing.assert_array_equal(ground[:, 0], [-1., 0.])
        with patch.object(correlation, "_momentum_eigensystems") as diagonalize:
            for Ts, grid in (([0., 1.], [-1., 0.]), ([np.nextafter(0., 1.)], [0., 1.])):
                with self.subTest(Ts=Ts, grid=grid), self.assertRaises(ValueError):
                    correlation.connected_autocorrelation_both_times(
                        4, .2, Ts, [0.], grid)
            diagonalize.assert_not_called()

    def test_shared_ed_and_weights_match_independent_calls(self):
        temperatures = [0., .5, np.inf]
        times, taus = [1., 0., -.2, 1.], [0., .1, .3]
        with patch.object(correlation, "build_hamiltonian",
                          wraps=correlation.build_hamiltonian) as build, \
             patch.object(correlation, "_thermal_log_weights",
                          wraps=correlation._thermal_log_weights) as weights:
            real, imaginary = correlation.connected_autocorrelation_both_times(
                6, .2, temperatures, times, taus)
        self.assertEqual(build.call_count, 4)
        weights.assert_called_once()
        for actual, grid, is_imaginary in ((real, times, False), (imaginary, taus, True)):
            expected = correlation.connected_autocorrelation(6, .2, temperatures, grid, is_imaginary)
            for result, baseline in zip(actual, expected):
                np.testing.assert_allclose(result, baseline, atol=2e-12)
                self.assertEqual(result.shape, (len(grid), 3))
                self.assertEqual(np.iscomplexobj(result), not is_imaginary)
            self.assertFalse(np.shares_memory(*actual))

    def test_empty_grids_and_invalid_imaginary_grid(self):
        with patch.object(correlation, "_momentum_eigensystems") as diagonalize:
            real, imaginary = correlation.connected_autocorrelation_both_times(4, .2, .5, [], [])
            self.assertEqual(real[0].shape, (0, 1))
            self.assertEqual(imaginary[0].shape, (0, 1))
            for invalid in ([np.inf], [[0.]], [1j], 1):
                with self.assertRaises(ValueError):
                    correlation.connected_autocorrelation_both_times(4, .2, .5, [0.], invalid)
            diagonalize.assert_not_called()
        for times, taus in (([], [0., .1]), ([0., .1], [])):
            with patch.object(correlation, "_uniform_connected", wraps=correlation._uniform_connected) as uniform, \
                 patch.object(correlation, "_local_from_average", wraps=correlation._local_from_average) as local:
                actual = correlation.connected_autocorrelation_both_times(4, .2, [.5, 0.], times, taus)
                uniform.assert_called_once()
                local.assert_called_once()
                self.assertEqual(uniform.call_args.args[2].shape[0], 2)
                self.assertEqual(local.call_args.args[2].shape[0], 2)
            for result, grid, imaginary in zip(actual, (times, taus), (False, True)):
                expected = correlation.connected_autocorrelation(4, .2, [.5, 0.], grid, imaginary)
                self.assertIsNot(result[0], result[1])
                self.assertFalse(np.shares_memory(*result))
                for value, baseline in zip(result, expected):
                    np.testing.assert_allclose(value, baseline, atol=2e-12)
                    self.assertEqual(value.shape, (len(grid), 2))
                    self.assertEqual(value.dtype, baseline.dtype)


class ImaginaryDirectionsTest(unittest.TestCase):
    def test_scan_shares_ed_weights_and_time_grid_without_real_time_work(self):
        temperatures, taus = [0., .5, np.inf], [0., .2, 1.]
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(correlation, "_momentum_eigensystems",
                          wraps=correlation._momentum_eigensystems) as diagonalize, \
             patch.object(correlation, "build_hamiltonian",
                          wraps=correlation.build_hamiltonian) as build, \
             patch.object(correlation, "_thermal_log_weights",
                          wraps=correlation._thermal_log_weights) as weights, \
             patch.object(correlation, "prepare_time_grid",
                          wraps=correlation.prepare_time_grid) as grid, \
             patch.object(correlation, "_spectral_correlation",
                          wraps=correlation._spectral_correlation) as spectral:
            path = scan.run_point(6, 0, .2, temperatures, taus, directory)
            diagonalize.assert_called_once()
            self.assertEqual(build.call_count, 4)
            weights.assert_called_once()
            grid.assert_called_once()
            self.assertTrue(spectral.call_count > 0)
            self.assertTrue(all(call.args[-1] is True for call in spectral.call_args_list))
            with np.load(path, allow_pickle=False) as saved:
                _, H, _ = full_matrices(6, .2)
                energies = np.linalg.eigvalsh(H)
                self.assertEqual(saved["gap"].shape, ())
                self.assertEqual(saved["gap"].dtype, np.float64)
                self.assertAlmostEqual(float(saved["gap"]), energies[1] - energies[0], places=12)
                for direction in ("zz", "xx"):
                    expected = correlation.connected_autocorrelation(
                        6, .2, temperatures, taus, True, direction=direction)
                    for name, baseline in zip(("average", "local"), expected):
                        np.testing.assert_allclose(saved[f"{name}_imaginary_time_{direction}"],
                                                   baseline, atol=3e-12)

    def test_gap_matches_full_space_with_empty_time_grid(self):
        for L, m in ((2, 0.), (3, .2), (5, -.3), (6, 1.)):
            with self.subTest(L=L, m=m), \
                 patch.object(correlation, "_momentum_eigensystems",
                              wraps=correlation._momentum_eigensystems) as diagonalize:
                times, zz, xx, gap = correlation.imaginary_connected_autocorrelations(
                    L, m, [0., .5, np.inf], [], return_gap=True)
                diagonalize.assert_called_once()
                _, H, _ = full_matrices(L, m)
                energies = np.linalg.eigvalsh(H)
                self.assertAlmostEqual(gap, energies[1] - energies[0], places=12)
                for array in (times, *zz, *xx):
                    self.assertEqual(array.shape, (0, 3))

    def test_gap_counts_multiplicity_across_all_sectors_without_threshold(self):
        cases = (
            ([[7., 8.], [], [-4., -1.], [-2., 3.]], 2.),
            ([[7., 8.], [], [-4., -3.], [-2., 3.]], 1.),
            ([[7., 8.], [], [-4., -1.], [-4., 3.]], 0.),
            ([[7., 8.], [], [0., 1.], [1e-14, 3.]], 1e-14),
        )
        for spectra, expected in cases:
            sectors = [(None, np.array(energies), None, False) for energies in spectra]
            with self.subTest(spectra=spectra), \
                 patch.object(correlation, "_momentum_eigensystems", return_value=sectors) as diagonalize:
                *_, gap = correlation.imaginary_connected_autocorrelations(
                    4, .2, [0., .5], [], return_gap=True)
                diagonalize.assert_called_once()
                self.assertEqual(gap, expected)

    def test_gap_option_preserves_default_result(self):
        args = (4, .2, [0., .5], [0., .1])
        original = correlation.imaginary_connected_autocorrelations(*args)
        with_gap = correlation.imaginary_connected_autocorrelations(*args, return_gap=True)
        self.assertEqual(len(original), 3)
        self.assertEqual(len(with_gap), 4)
        for actual, expected in zip(with_gap, original):
            np.testing.assert_array_equal(actual, expected)

    def test_nonfinite_gap_is_rejected_before_writing(self):
        zeros = np.zeros((1, 1))
        for gap in (np.nan, np.inf):
            with self.subTest(gap=gap), tempfile.TemporaryDirectory() as directory, \
                 patch.object(correlation, "imaginary_connected_autocorrelations",
                              return_value=(zeros, (zeros, zeros), (zeros, zeros), gap)):
                with self.assertRaisesRegex(FloatingPointError, "Nonfinite.*gap"):
                    scan.run_point(4, 0, .2, [.5], [0.], directory)
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_empty_times_and_invalid_inputs_skip_ed(self):
        with patch.object(correlation, "_momentum_eigensystems") as diagonalize:
            times, zz, xx = correlation.imaginary_connected_autocorrelations(4, .2, [0., .5], [])
            for array in (times, *zz, *xx):
                self.assertEqual(array.shape, (0, 2))
                self.assertEqual(array.dtype, np.float64)
            self.assertIsNot(zz[0], xx[0])
            for overrides in (dict(L=1), dict(m=np.nan), dict(Ts=-1), dict(taus=[np.inf]),
                              dict(taus=[-1., 0.]), dict(return_gap="yes"),
                              dict(L=1, return_gap=True)):
                args = dict(L=4, m=.2, Ts=.5, taus=[0., 1.])
                args.update(overrides)
                with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                    correlation.imaginary_connected_autocorrelations(**args)
            diagonalize.assert_not_called()


class AutocorrelationScanTest(unittest.TestCase):
    def setUp(self):
        # Keep numerical tests small regardless of the production scan grids.
        temperatures = ", ".join(f"{i / 100:.2f}" for i in range(1, 101))
        self.template = f'''sizes = [4, 6]
ms = [0.0, 0.2]
temperatures = [{temperatures}]
imaginary_times = [0.0, 0.1, 0.5, 1.0]
workers = 2
threads = 1
memory_gib = 8.0
output_dir = "data/autocorrelation"
'''

    def write_config(self, directory, source=None):
        path = Path(directory) / "scan.toml"
        path.write_text(self.template if source is None else source, encoding="utf-8")
        return path

    def test_config_validation_and_relative_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_config(directory)
            config, _ = scan.load_config(path)
            self.assertEqual(len(config["temperatures"]), 100)
            self.assertEqual(config["output_dir"], Path(directory).resolve() / "data/autocorrelation")
            invalid = [
                ("sizes = [4, 6]", "sizes = [4, 4]"),
                ("sizes = [4, 6]", "sizes = [4.0]"),
                ("sizes = [4, 6]", "sizes = [33]"),
                ("sizes = [4, 6]", "sizes = { start = 4, stop = 6, length = 2 }"),
                ("ms = [0.0, 0.2]", "ms = [0.0, -0.0]"),
                ("ms = [0.0, 0.2]", "ms = [inf]"),
                ("ms = [0.0, 0.2]", "ms = [true]"),
                ("ms = [0.0, 0.2]", "ms = 0.2"),
                ("ms = [0.0, 0.2]", 'ms = ["0.2"]'),
                ("ms = [0.0, 0.2]", "ms = { start = 0, stop = 0, length = 2, critical = true }"),
                ("0.01, 0.02", "-0.01, 0.02"),
                ("0.01, 0.02", "nan, 0.02"),
                ("0.01, 0.02", "-inf, 0.02"),
                ("imaginary_times = [0.0, 0.1, 0.5, 1.0]", "imaginary_times = []"),
                ("imaginary_times = [0.0, 0.1, 0.5, 1.0]", "imaginary_times = [inf]"),
                ("workers = 2", "workers = 0"),
                ("threads = 1", "threads = true"),
                ("memory_gib = 8.0", "memory_gib = 0"),
                ("memory_gib = 8.0", "memory_gib = true"),
                ("memory_gib = 8.0", "memory_gib = inf"),
                ('output_dir = "data/autocorrelation"', 'output_dir = ""'),
                ("sizes =", "size ="),
            ]
            for old, new in invalid:
                with self.subTest(new=new), self.assertRaises(ValueError):
                    scan.load_config(self.write_config(directory, self.template.replace(old, new)))
            valid = self.template.replace("0.01, 0.02", "0.0, inf")
            config, _ = scan.load_config(self.write_config(directory, valid))
            self.assertEqual(config["temperatures"][0], 0.)
            self.assertEqual(config["temperatures"][-1], np.inf)

    def test_obsolete_real_time_and_direction_options_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for option in ('real_times = [0.0]', 'direction = "xx"'):
                path = self.write_config(directory, self.template + option + "\n")
                with self.subTest(option=option), self.assertRaisesRegex(ValueError, "Unknown config keys"):
                    scan.load_config(path)

    def test_task_granularity_and_thread_limits(self):
        def completed(*args):
            future = Future()
            future.set_result(Path("result.npz"))
            return future

        with tempfile.TemporaryDirectory() as directory:
            config_path = self.write_config(directory)
            with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2"}), \
                 patch.object(sys, "argv", ["scan", "--config", str(config_path)]), \
                 patch.object(scan, "ProcessPoolExecutor") as executor, redirect_stdout(io.StringIO()):
                executor.return_value.__enter__.return_value.submit.side_effect = completed
                scan.main()
                calls = executor.return_value.__enter__.return_value.submit.call_args_list
                self.assertEqual([(call.args[1], call.args[3]) for call in calls],
                                 [(6, 0.), (6, .2), (4, 0.), (4, .2)])
                self.assertTrue(all(len(call.args[4]) == 100 for call in calls))
                self.assertEqual(executor.call_args.kwargs["max_workers"], 2)
                self.assertEqual(executor.call_args.kwargs["mp_context"].get_start_method(), "spawn")
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
                    self.assertEqual(os.environ[name], "1")
            config_path = self.write_config(directory, self.template.replace("threads = 1", "threads = 2"))
            with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2"}), \
                 patch.object(sys, "argv", ["scan", "--config", str(config_path)]), \
                 patch.object(scan, "ProcessPoolExecutor") as executor, redirect_stdout(io.StringIO()), \
                 patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as error:
                scan.main()
            self.assertEqual(error.exception.code, 2)
            executor.assert_not_called()

    def test_invalid_slurm_cpu_count_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = self.write_config(directory)
            with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "invalid"}, clear=True), \
                 patch.object(sys, "argv", ["scan", "--config", str(config_path)]), \
                 patch.object(scan, "ProcessPoolExecutor") as executor, \
                 patch("sys.stderr", new_callable=io.StringIO) as stderr, \
                 self.assertRaises(SystemExit) as error:
                scan.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("invalid", stderr.getvalue())
            executor.assert_not_called()
            self.assertFalse((Path(directory) / "data").exists())

    def test_config_defaults_bom_and_missing_keys(self):
        source = "\n".join(line for line in self.template.splitlines()
                           if not line.startswith(("workers =", "threads =", "output_dir =")))
        with tempfile.TemporaryDirectory() as directory:
            config, saved_source = scan.load_config(self.write_config(directory, "\ufeff" + source))
            self.assertEqual(saved_source, source)
            self.assertEqual((config["workers"], config["threads"]), (1, 1))
            self.assertEqual(config["output_dir"], Path(directory).resolve() / "data/autocorrelation")
            missing = "\n".join(line for line in source.splitlines()
                                if not line.startswith(("ms =", "imaginary_times =")))
            with self.assertRaisesRegex(ValueError, "Missing config keys: imaginary_times, ms"):
                scan.load_config(self.write_config(directory, missing))

    def test_range_tables_expand_with_inclusive_endpoints(self):
        source = '''sizes = [4, 6]
ms = { start = 0.0, stop = 1.0, length = 51 }
temperatures = { start = 0.0, stop = 10.0, length = 101, scale = "linear" }
imaginary_times = { start = -1, stop = 4, length = 201, scale = "log10" }
'''
        with tempfile.TemporaryDirectory() as directory:
            config, saved_source = scan.load_config(self.write_config(directory, source))
        self.assertEqual(saved_source, source)
        for key, expected in (
            ("ms", np.linspace(0, 1, 51)),
            ("temperatures", np.linspace(0, 10, 101)),
            ("imaginary_times", np.logspace(-1, 4, 201)),
        ):
            self.assertEqual(len(config[key]), len(expected))
            self.assertEqual((config[key][0], config[key][-1]), (expected[0], expected[-1]))
            np.testing.assert_allclose(config[key], expected, rtol=3e-15, atol=1e-15)
        self.assertEqual(scan.config_grid(dict(start=2, stop=2, length=1), "ms"), [2])
        self.assertEqual(scan.config_grid(dict(start=1, stop=0, length=3), "ms"), [0., .5, 1.])
        self.assertEqual(scan.config_grid(dict(start=-1e308, stop=1e308, length=3), "ms"),
                         [-1e308, 0., 1e308])

    def test_loading_sorts_explicit_fields_without_replacing_values(self):
        cases = [
            [1., .66, 0., .64], [.66, .655, .64], [0.], [.78, .53],
        ]
        with tempfile.TemporaryDirectory() as directory:
            for fields in cases:
                source = self.template.replace("ms = [0.0, 0.2]", f"ms = {fields}")
                with self.subTest(fields=fields):
                    config, saved_source = scan.load_config(self.write_config(directory, source))
                    self.assertEqual(config["ms"], sorted(fields))
                    self.assertEqual(saved_source, source)

    def test_only_fields_and_temperatures_are_sorted(self):
        values = [2, 0, 1]
        for name in ("ms", "temperatures", "imaginary_times"):
            with self.subTest(name=name):
                expected = [0, 1, 2] if name in ("ms", "temperatures") else values
                self.assertEqual(scan.config_grid(values, name), expected)
                self.assertEqual(values, [2, 0, 1])
        self.assertEqual(scan.config_grid([6, 4], "sizes"), [6, 4])

    def test_range_flags_add_and_sort_without_replacing_or_duplicating_values(self):
        for name, option, extra in (("ms", "critical", .655), ("temperatures", "zero", 0.)):
            for scale in ("linear", "log10"):
                value = dict(start=.64, stop=.66, length=3, scale=scale)
                original = scan.config_grid(value, name)
                for enabled in (False, True):
                    with self.subTest(name=name, scale=scale, enabled=enabled):
                        configured = dict(value, **{option: enabled})
                        actual = scan.config_grid(configured, name)
                        self.assertEqual(actual, sorted(original + ([extra] if enabled else [])))
                        self.assertEqual(configured, dict(value, **{option: enabled}))
            value = dict(start=extra, stop=1., length=2, **{option: True})
            self.assertEqual(scan.config_grid(value, name), [extra, 1.])

    def test_range_flags_require_booleans_and_the_correct_grid(self):
        for name, option in (("ms", "critical"), ("temperatures", "zero")):
            for invalid in (0, 1, "true", [], {}):
                with self.subTest(name=name, invalid=invalid), \
                     self.assertRaisesRegex(ValueError, f"{name}.{option} must be a boolean"):
                    scan.config_grid(dict(start=0, stop=1, length=2, **{option: invalid}), name)
            for other in ("temperatures" if name == "ms" else "ms", "imaginary_times"):
                with self.subTest(name=other, option=option), self.assertRaises(ValueError):
                    scan.config_grid(dict(start=0, stop=1, length=2, **{option: True}), other)

    def test_invalid_range_tables_are_rejected(self):
        invalid = [
            '{ start = 0, stop = 1 }',
            '{ start = 0, stop = 1, length = 3, step = 0.5 }',
            '{ start = 0, stop = 1, length = 0 }',
            '{ start = 0, stop = 1, length = true }',
            '{ start = 0, stop = 1, length = 3.0 }',
            '{ start = true, stop = 1, length = 3 }',
            '{ start = 0, stop = inf, length = 3 }',
            '{ start = nan, stop = 1, length = 3 }',
            '{ start = 0, stop = 1, length = 3, scale = "log" }',
            '{ start = 0, stop = 400, length = 3, scale = "log10" }',
            '{ start = -400, stop = 0, length = 3, scale = "log10" }',
            '{ start = -1, stop = 1, length = 3 }',
        ]
        old = next(line for line in self.template.splitlines() if line.startswith("temperatures ="))
        with tempfile.TemporaryDirectory() as directory:
            for table in invalid:
                with self.subTest(table=table), self.assertRaises(ValueError):
                    source = self.template.replace(old, "temperatures = " + table)
                    scan.load_config(self.write_config(directory, source))

    def test_six_rank_partition_covers_every_point_once_and_balances_sizes(self):
        sizes, ms = list(range(4, 24, 2)), [i / 100 for i in range(100)]
        assigned = []
        counts = []
        for rank in range(6):
            with patch.dict(os.environ, {"SLURM_NTASKS": "6", "SLURM_PROCID": str(rank)}, clear=True):
                actual_rank, ranks, points = scan.slurm_tasks(sizes, ms)
            self.assertEqual((actual_rank, ranks), (rank, 6))
            self.assertEqual([p[0] for p in points], sorted([p[0] for p in points], reverse=True))
            counts.append({L: sum(point[0] == L for point in points) for L in sizes})
            assigned.extend(points)
        self.assertEqual(len(assigned), 1000)
        self.assertEqual(set(assigned), {(L, index, m) for L in sizes for index, m in enumerate(ms)})
        for L in sizes:
            self.assertLessEqual(max(c[L] for c in counts) - min(c[L] for c in counts), 1)

    def test_memory_sector_counts_match_quspin(self):
        for L in range(2, 11):
            actual = scan.momentum_dimensions(L)
            expected = [correlation.pxp_basis_1d(L, kblock=k).Ns for k in range(L)]
            self.assertEqual(actual, expected)
        self.assertEqual(sum(scan.momentum_dimensions(30)), 1860498)

    def test_memory_budget_respects_slurm_and_explicit_limit(self):
        cases = [
            ({}, {"memory_gib": 8}, 8),
            ({"SLURM_MEM_PER_NODE": "4096"}, {"memory_gib": 8}, 4),
            ({"SLURM_MEM_PER_NODE": "16384"}, {"memory_gib": 8}, 8),
            ({"SLURM_MEM_PER_CPU": "2048", "SLURM_CPUS_PER_TASK": "4"}, {}, 8),
            ({"SLURM_MEM_PER_NODE": "0"}, {"memory_gib": 8}, 8),
            ({"SLURM_TASKS_PER_NODE": "1(x8)"}, {"memory_gib": 8}, 8),
            ({"SLURM_STEP_TASKS_PER_NODE": "1(x2),1", "SLURM_TASKS_PER_NODE": "2(x3)"},
             {"memory_gib": 8}, 8),
        ]
        for environment, config, expected in cases:
            with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True):
                self.assertEqual(scan.memory_budget(config), expected * 2**30)
        for environment in ({}, {"SLURM_MEM_PER_NODE": "0"}, {"SLURM_MEM_PER_NODE": "-1"},
                            {"SLURM_MEM_PER_CPU": "1000"}, {"SLURM_NTASKS_PER_NODE": "2"},
                            {"SLURM_TASKS_PER_NODE": "2(x4)"}, {"SLURM_TASKS_PER_NODE": "1(x0)"}):
            with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True):
                with self.assertRaises(ValueError):
                    scan.memory_budget({})

    def test_memory_preflight_allows_throttling_and_rejects_oversized_points(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            config_path = self.write_config(directory)
            config, _ = scan.load_config(config_path)
            config["memory_gib"] = 1.25
            points = [(4, 0, 0.), (4, 1, .2)]
            with redirect_stdout(io.StringIO()):
                for workers in (1, 2):
                    budget, estimates, actual_workers = scan.check_memory(config, points, workers)
                    self.assertEqual(budget, .75 * 2**30)
                    self.assertEqual(estimates, {4: scan.estimate_point_memory(4, config)})
                    self.assertEqual(actual_workers, 1)
            self.assertGreater(scan.estimate_point_memory(30, config), 1024 * 2**30)
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "exceeds budget"):
                scan.check_memory(config, [(30, 0, 0.)], 1)
            self.assertFalse(config["output_dir"].exists())
        with patch.dict(os.environ, {}, clear=True):
            scan.check_memory({}, [], 0)

    def test_saved_times_include_zero_and_infinite_temperatures(self):
        temperatures, times = [0., 1., np.inf], [.1, 1e4]
        with tempfile.TemporaryDirectory() as directory:
            path = scan.run_point(4, 0, .2, temperatures, times, directory)
            self.assertEqual(path.parent, Path(directory) / "L=4")
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["imaginary_times_input"], times)
                np.testing.assert_allclose(saved["imaginary_times"], [[.1, 5e-6, 0.], [1e4, .5, 0.]], atol=1e-16)
                for direction in ("zz", "xx"):
                    for column, T in enumerate(temperatures):
                        expected = correlation.connected_autocorrelation(
                            4, .2, T, times, True, direction=direction)
                        for name, baseline in zip(("average", "local"), expected):
                            np.testing.assert_allclose(saved[f"{name}_imaginary_time_{direction}"][:, column],
                                                       baseline[:, 0], atol=3e-12)

    def test_bad_slurm_environment_and_run_id_fail_before_pool(self):
        for environment in (
            {"SLURM_NTASKS": "6"},
            {"SLURM_NTASKS": "0"},
            {"SLURM_NTASKS": "6", "SLURM_PROCID": "6"},
            {"SLURM_NTASKS": "6", "SLURM_PROCID": "-1"},
            {"SLURM_NTASKS": "invalid"},
        ):
            with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True):
                with self.assertRaises(ValueError):
                    scan.slurm_tasks([4], [0.])
        with tempfile.TemporaryDirectory() as directory:
            config_path = self.write_config(directory)
            for extra in ([], ["--run-id", "../escape"], ["--run-id", ".."]):
                with self.subTest(extra=extra), \
                     patch.dict(os.environ, {"SLURM_NTASKS": "6", "SLURM_PROCID": "0"}, clear=True), \
                     patch.object(sys, "argv", ["scan", "--config", str(config_path), *extra]), \
                     patch.object(scan, "ProcessPoolExecutor") as executor, \
                     patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as error:
                    scan.main()
                self.assertEqual(error.exception.code, 2)
                executor.assert_not_called()
            self.assertFalse((Path(directory) / "data").exists())

    def test_six_simulated_ranks_read_back_by_size_with_one_config(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.template.replace("workers = 2", "workers = 1")
            config_path = self.write_config(directory, source)
            command = [sys.executable, scan.__file__, "--config", str(config_path), "--run-id", "six-ranks"]
            base_env = {key: value for key, value in os.environ.items() if not key.startswith("SLURM_")}
            processes = []
            try:
                for rank in range(6):
                    processes.append(subprocess.Popen(
                        command, env=dict(base_env, SLURM_NTASKS="6", SLURM_PROCID=str(rank),
                                          SLURM_CPUS_PER_TASK="1"),
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    ))
                for rank, process in enumerate(processes):
                    stdout, stderr = process.communicate(timeout=180)
                    self.assertEqual(process.returncode, 0, stdout + stderr)
                    if rank >= 4:
                        self.assertIn("No assigned points", stdout)
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()
            config, _ = scan.load_config(config_path)
            run = config["output_dir"] / "six-ranks"
            saved_config, saved_source = scan.load_config(run / "config.toml")
            self.assertEqual(saved_source, source)
            for key in ("sizes", "ms", "temperatures", "imaginary_times"):
                self.assertEqual(saved_config[key], config[key])
            expected = {
                run / f"L={L}" / f"autocorrelation_L={L}_m_index={index:04d}.npz": (L, index, m)
                for L in saved_config["sizes"] for index, m in enumerate(saved_config["ms"])
            }
            paths = list(run.glob("L=*/autocorrelation_L=*_m_index=*.npz"))
            self.assertEqual(set(paths), set(expected))
            self.assertEqual(list(run.rglob("*.tmp")), [])
            self.assertEqual(list(run.rglob("config.toml")), [run / "config.toml"])
            self.assertEqual((run / "config.toml").read_text(encoding="utf-8"), source)
            self.assertEqual({p.name for p in run.iterdir() if p.is_dir()}, {"L=4", "L=6"})
            self.assertEqual(len(list(run.glob(".rank_*"))), 6)
            for path in paths:
                with np.load(path, allow_pickle=False) as saved:
                    L, m = int(saved["L"]), float(saved["m"])
                    self.assertEqual((L, int(saved["m_index"]), m), expected[path])
                    self.assertEqual(path.parent.name, f"L={L}")
                    self.assertFalse(any("real_time" in key for key in saved.files))
                    for direction in ("zz", "xx"):
                        expected_traces = correlation.connected_autocorrelation(
                            L, m, config["temperatures"], config["imaginary_times"], True,
                            direction=direction)
                        for name, values in zip(("average", "local"), expected_traces):
                            np.testing.assert_allclose(saved[f"{name}_imaginary_time_{direction}"],
                                                       values, atol=3e-12)
            before = {path: path.read_bytes() for path in run.rglob("*") if path.is_file()}
            for rank in (0, 1, 5):
                retry = subprocess.run(command, env=dict(base_env, SLURM_NTASKS="6", SLURM_PROCID=str(rank)),
                                       capture_output=True, text=True, timeout=30)
                self.assertNotEqual(retry.returncode, 0)
                self.assertIn("FileExistsError", retry.stderr)
                self.assertEqual(before, {path: path.read_bytes() for path in run.rglob("*") if path.is_file()})

    def test_spawned_results_match_serial_for_all_temperatures(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.template.replace("threads = 1", "threads = 2")
            source = source.replace("ms = [0.0, 0.2]",
                                    'ms = { start = 0.0, stop = 0.2, length = 2, scale = "linear" }')
            config_path = self.write_config(directory, source)
            process = subprocess.run(
                [sys.executable, scan.__file__, "--config", str(config_path)],
                env=dict(os.environ, SLURM_CPUS_PER_TASK="4"),
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            config, _ = scan.load_config(config_path)
            runs = list(config["output_dir"].iterdir())
            self.assertEqual(len(runs), 1)
            self.assertEqual((runs[0] / "config.toml").read_text(encoding="utf-8"), source)
            self.assertEqual(list(runs[0].rglob("config.toml")), [runs[0] / "config.toml"])
            self.assertEqual({p.name for p in runs[0].iterdir() if p.is_dir()}, {"L=4", "L=6"})
            paths = list(runs[0].glob("L=*/autocorrelation_L=*_m_index=*.npz"))
            self.assertEqual(set(paths), {
                runs[0] / f"L={L}" / f"autocorrelation_L={L}_m_index={index:04d}.npz"
                for L in config["sizes"] for index in range(len(config["ms"]))
            })
            self.assertEqual(list(runs[0].rglob("*.tmp")), [])
            seen = set()
            for path in paths:
                with np.load(path, allow_pickle=False) as saved:
                    L, m = int(saved["L"]), float(saved["m"])
                    self.assertEqual(path.parent.name, f"L={L}")
                    seen.add((L, m))
                    self.assertEqual(m, config["ms"][int(saved["m_index"])])
                    np.testing.assert_array_equal(saved["temperatures"], config["temperatures"])
                    np.testing.assert_array_equal(saved["imaginary_times_input"], config["imaginary_times"])
                    fractions = np.array(config["imaginary_times"]) / max(config["imaginary_times"])
                    np.testing.assert_array_equal(saved["imaginary_times"],
                                                  fractions[:, None] * .5 / np.array(config["temperatures"]))
                    self.assertEqual(set(saved.files), {
                        "L", "m", "m_index", "temperatures", "imaginary_times_input", "imaginary_times",
                        "elapsed_seconds", "gap", "average_imaginary_time_zz", "local_imaginary_time_zz",
                        "average_imaginary_time_xx", "local_imaginary_time_xx",
                    })
                    for direction in ("zz", "xx"):
                        columns = [correlation.connected_autocorrelation(
                            L, m, T, config["imaginary_times"], True, direction=direction)
                            for T in config["temperatures"]]
                        expected = tuple(np.concatenate([column[i] for column in columns], axis=1)
                                         for i in (0, 1))
                        for observable, baseline in zip(("average", "local"), expected):
                            actual = saved[f"{observable}_imaginary_time_{direction}"]
                            np.testing.assert_allclose(actual, baseline, atol=3e-12)
                            self.assertEqual(actual.shape, (len(config["imaginary_times"]), 100))
                    for name in saved.files:
                        self.assertFalse(np.iscomplexobj(saved[name]))
            self.assertEqual(seen, {(L, m) for L in config["sizes"] for m in config["ms"]})

    def test_existing_result_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            args = (4, 0, .2, [1.], [0.], directory)
            path = scan.run_point(*args)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                scan.run_point(*args)
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(path.with_suffix(".npz.tmp").exists())

    def test_competing_writer_cannot_remove_active_temporary_file(self):
        save = np.savez_compressed
        with tempfile.TemporaryDirectory() as directory:
            args = (4, 0, .2, [1.], [0.], directory)

            def competing_save(handle, **arrays):
                with self.assertRaises(FileExistsError):
                    scan.run_point(*args)
                self.assertTrue(Path(handle.name).exists())
                save(handle, **arrays)

            with patch.object(np, "savez_compressed", side_effect=competing_save):
                path = scan.run_point(*args)
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(int(saved["L"]), 4)
            self.assertFalse(path.with_suffix(".npz.tmp").exists())

    def test_failed_write_cleans_its_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(np, "savez_compressed", side_effect=OSError("write failed")), \
                 self.assertRaisesRegex(OSError, "write failed"):
                scan.run_point(4, 0, .2, [1.], [0.], directory)
            self.assertEqual(list((Path(directory) / "L=4").iterdir()), [])

    def test_successful_write_does_not_unlink_a_later_writers_temporary_file(self):
        replace = Path.replace

        def publish_then_compete(temporary, target):
            result = replace(temporary, target)
            # Another writer can acquire this name immediately after publication.
            temporary.write_bytes(b"next writer")
            return result

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(Path, "replace", autospec=True, side_effect=publish_then_compete):
            path = scan.run_point(4, 0, .2, [1.], [0.], directory)
            self.assertTrue(path.is_file())
            self.assertEqual(path.with_suffix(".npz.tmp").read_bytes(), b"next writer")


if __name__ == "__main__":
    unittest.main()
