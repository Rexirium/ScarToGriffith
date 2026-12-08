"""Check: python -m unittest pxp_model.tests.test_plot_pxp_autocorrelation"""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..plot_pxp_autocorrelation import M_INDICES, fit_decay_models, main, plot_autocorrelation


class AutocorrelationPlotTest(unittest.TestCase):
    def test_reads_both_directions_from_new_scan_and_labels_xx_outputs(self):
        from ..pxp_autocorrelation_scan import run_point

        with tempfile.TemporaryDirectory() as directory, \
             patch("pxp_model.plot_pxp_autocorrelation.M_INDICES", (0,)):
            path = run_point(4, 0, .2, [.5], [0., .1, .3, 1.], directory)
            with np.load(path, allow_pickle=False) as data:
                for direction in ("zz", "xx"):
                    fig, fits, temperature = plot_autocorrelation(
                        directory, L=4, direction=direction, xscale="linear", yscale="linear",
                        fitting=False)
                    try:
                        self.assertEqual((fits, temperature), ([], .5))
                        self.assertIn(direction.upper(), fig._suptitle.get_text())
                        for ax, observable in zip(fig.axes, ("local", "average")):
                            np.testing.assert_allclose(ax.lines[0].get_ydata(),
                                                       data[f"{observable}_imaginary_time_{direction}"][:, 0])
                    finally:
                        plt.close(fig)
            output = Path(directory) / "figures"
            with patch("sys.argv", ["plot", "--data-dir", directory, "--L", "4", "--direction", "xx",
                                    "--output-dir", str(output)]):
                main()
            self.assertTrue((output / "pxp_autocorrelation_xx_T=0.5_L=4.png").is_file())
            with (output / "pxp_autocorrelation_fits_xx_T=0.5_L=4.csv").open() as stream:
                self.assertEqual({row["direction"] for row in csv.DictReader(stream)}, {"xx"})

    def test_legacy_direction_cannot_be_mislabeled(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch("pxp_model.plot_pxp_autocorrelation.M_INDICES", (0,)):
            size_dir = Path(directory) / "L=4"
            size_dir.mkdir()
            path = size_dir / "autocorrelation_L=4_m_index=0000.npz"
            for saved_direction, requested in (("zz", "xx"), ("xx", "zz")):
                np.savez(path, L=4, m=.2, temperatures=[.5], imaginary_times=[[.1], [1.]],
                         direction=saved_direction, local_imaginary_time=[[.5], [.2]],
                         average_imaginary_time=[[.1], [.05]])
                with self.assertRaisesRegex(ValueError, "No saved"):
                    plot_autocorrelation(directory, L=4, direction=requested)
            with self.assertRaisesRegex(ValueError, "direction"):
                plot_autocorrelation(directory, direction="yy")

    def test_fits_known_exponential_and_cosh_by_temperature(self):
        tau = np.geomspace(.1, 100., 80)
        for T, amplitude, gamma in ((0., .7, .06), (.005, .2, .06), (.1, .3, 0.)):
            with self.subTest(T=T):
                values = (amplitude * np.exp(-gamma * tau) if T == 0
                          else amplitude * np.cosh(gamma * (tau - .5 / T)))
                grid, predicted, fits = fit_decay_models(tau, values, T=T)
                fit, = fits
                self.assertTrue(fit["selected"])
                self.assertEqual(fit["model"], "exponential" if T == 0 else "cosh")
                self.assertAlmostEqual(fit["amplitude"], amplitude)
                self.assertAlmostEqual(fit["gamma"], gamma)
                expected = (amplitude * np.exp(-gamma * grid) if T == 0
                            else amplitude * np.cosh(gamma * (grid - .5 / T)))
                np.testing.assert_allclose(predicted, expected, rtol=1e-7)
                self.assertLess(fit["rmse_log"], 1e-8)
                self.assertEqual(fit["n_points"], 80)

    def test_cosh_fit_avoids_overflow_at_large_beta_gamma(self):
        tau = np.geomspace(.01, 500., 80)
        argument = 1.6 * (tau - 500.)
        values = .5 * (np.exp(-700. + argument) + np.exp(-700. - argument))
        with np.errstate(over="raise", invalid="raise"):
            grid, predicted, fits = fit_decay_models(tau, values, T=.001)
        fit, = fits
        self.assertAlmostEqual(fit["gamma"], 1.6)
        np.testing.assert_allclose(fit["amplitude"], np.exp(-700.), rtol=1e-7, atol=0)
        argument = 1.6 * (grid - 500.)
        expected = .5 * (np.exp(-700. + argument) + np.exp(-700. - argument))
        np.testing.assert_allclose(predicted, expected, rtol=1e-7, atol=0)

    def test_fit_rejects_invalid_temperatures(self):
        for T in (-1., np.nan, np.inf):
            with self.subTest(T=T), self.assertRaisesRegex(ValueError, "finite T >= 0"):
                fit_decay_models([1., 2., 3.], [.3, .2, .1], T=T)

    def test_uses_valid_samples_beyond_display_limits(self):
        tau = np.array([0., .01, .1, 1., 10., 1e3, 1e5, 2e5, 3e5])
        values = np.ma.array(200. * np.exp(-5e-4 * tau), mask=[False]*8 + [True])
        values[7] = -1.
        grid, _, fits = fit_decay_models(tau, values)
        fit, = fits
        self.assertEqual(fit["model"], "exponential")
        self.assertAlmostEqual(fit["amplitude"], 200.)
        self.assertAlmostEqual(fit["gamma"], 5e-4)
        self.assertEqual(fit["n_points"], 6)
        np.testing.assert_allclose(grid[[0, -1]], [.01, 1e5])
        with self.assertRaisesRegex(ValueError, "three distinct"):
            fit_decay_models([1., 2., 3., 4.], [0., -1., .2, np.nan])

    def test_both_observables_use_selected_temperature_and_log_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            size_dir = Path(directory) / "L=26"
            size_dir.mkdir()
            tau = np.array([0., .1, 1., 10., 100.])
            for index in M_INDICES:
                local = np.array([1., .8, .4, .01, 0.]) / (1 + index)
                np.savez(
                    size_dir / f"autocorrelation_L=26_m_index={index:04d}.npz",
                    L=26, m=index / 50, temperatures=[.5, 0.],
                    imaginary_times=np.column_stack((tau / 50, tau)),
                    local_imaginary_time=np.column_stack((np.ones(5), local)),
                    average_imaginary_time=np.column_stack((np.ones(5), local / 26)),
                )
            fig, fits, _ = plot_autocorrelation(directory, T=0)
            self.addCleanup(plt.close, "all")
            self.assertEqual(len(fits), 20)
            self.assertEqual(sum(fit["selected"] for fit in fits), 20)
            self.assertEqual({fit["model"] for fit in fits}, {"exponential"})
            self.assertEqual(len(fig.axes), 2)
            np.testing.assert_allclose(fig.axes[0].get_xlim(), [.1, 100.])
            np.testing.assert_allclose(fig.axes[1].get_xlim(), [.1, 1e3])
            self.assertEqual(len(fig.legends), 1)
            self.assertEqual([text.get_text() for text in fig.legends[0].get_texts()],
                             [rf"$m={index / 50:g}$" for index in M_INDICES])
            for observable, ax in zip(("local", "average"), fig.axes):
                self.assertIsNone(ax.get_legend())
                self.assertEqual((ax.get_xscale(), ax.get_yscale()), ("log", "log"))
                self.assertEqual(ax.get_ylim(), (1e-12, 1.))
                self.assertEqual((ax.xaxis.get_transform().base, ax.yaxis.get_transform().base),
                                 (10, 10))
                self.assertEqual(len(ax.lines), 20)
                self.assertEqual(len({line.get_color() for line in ax.lines}), 10)
                for index, line in zip(M_INDICES, ax.lines):
                    np.testing.assert_array_equal(line.get_xdata(), tau)
                    values = line.get_ydata()
                    np.testing.assert_array_equal(values.mask, [True, False, False, False, True])
                    expected = np.array([.8, .4, .01]) / (1 + index)
                    if observable == "average":
                        expected /= 26
                    np.testing.assert_allclose(values.compressed(), expected)
                    self.assertEqual(line.get_label(), rf"$m={index / 50:g}$")
                for solid, dashed in zip(ax.lines[:10], ax.lines[10:]):
                    self.assertEqual(dashed.get_color(), solid.get_color())
                    self.assertEqual(dashed.get_linestyle(), "--")
                    np.testing.assert_allclose(dashed.get_xdata()[[0, -1]], [.1, 10.])
            fig.canvas.draw()

    def test_selects_size_and_temperature_by_value_or_defaults_to_first(self):
        self.addCleanup(plt.close, "all")
        with tempfile.TemporaryDirectory() as directory:
            size_dir = Path(directory) / "L=12"
            size_dir.mkdir()
            tau = np.array([0., .1, 1., 10., 100.])
            for temperatures in ([.5, 0., 1.], [.5, 1.]):
                times = np.column_stack([tau / (1 + T) for T in temperatures])
                local = np.column_stack([np.exp(-tau / (2 + T)) for T in temperatures])
                for index in M_INDICES:
                    np.savez(
                        size_dir / f"autocorrelation_L=12_m_index={index:04d}.npz",
                        L=12, m=index / 50, temperatures=temperatures,
                        imaginary_times=times, local_imaginary_time=local,
                        average_imaginary_time=local / 12,
                    )
                for requested in [None, *temperatures]:
                    T = temperatures[0] if requested is None else requested
                    T_index = temperatures.index(T)
                    with self.subTest(temperatures=temperatures, T=requested):
                        fig, fits, _ = plot_autocorrelation(directory, L=12, T=requested)
                        self.assertIn(f"L=12, T={T:g}", fig._suptitle.get_text())
                        self.assertEqual({(fit["L"], fit["T_index"], fit["T"]) for fit in fits},
                                         {(12, T_index, T)})
                        self.assertEqual({fit["model"] for fit in fits},
                                         {"exponential" if T == 0 else "cosh"})
                        for ax, factor in zip(fig.axes, (1, 12)):
                            line = ax.lines[0]
                            np.testing.assert_allclose(line.get_xdata(), tau / (1 + T))
                            if T > 0:
                                np.testing.assert_allclose(ax.get_xlim(), tau[[1, -1]] / (1 + T))
                            np.testing.assert_allclose(line.get_ydata().compressed(),
                                                       np.exp(-tau[1:] / (2 + T)) / factor)
                        plt.close(fig)

            output_dir = Path(directory) / "figures"
            with patch("sys.argv", ["plot_pxp_autocorrelation.py", "--data-dir", directory,
                                    "--L", "12", "--T", "1.00000000001",
                                    "--xscale", "linear", "--yscale", "linear",
                                    "--output-dir", str(output_dir)]), \
                 patch("pxp_model.plot_pxp_autocorrelation.plot_autocorrelation",
                       wraps=plot_autocorrelation) as plot:
                main()
                self.assertEqual(plot.call_args.kwargs["xscale"], "linear")
                self.assertEqual(plot.call_args.kwargs["yscale"], "linear")
            self.assertTrue((output_dir / "pxp_autocorrelation_T=1_L=12.png").is_file())
            with (output_dir / "pxp_autocorrelation_fits_T=1_L=12.csv").open(
                    newline="", encoding="utf-8") as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual(len(records), 20)
            self.assertEqual({row["model"] for row in records}, {"cosh"})
            self.assertTrue(all(float(row["gamma"]) >= 0 for row in records))
            self.assertNotIn("alpha", records[0])
            self.assertEqual({(row["L"], row["T_index"], row["T"]) for row in records},
                             {("12", "1", "1.0")})

    def test_axis_scales_keep_saved_samples_and_fit_results(self):
        self.addCleanup(plt.close, "all")
        with tempfile.TemporaryDirectory() as directory, \
             patch("pxp_model.plot_pxp_autocorrelation.M_INDICES", (0,)):
            size_dir = Path(directory) / "L=26"
            size_dir.mkdir()
            tau = np.array([0., .1, 1., 2., 5., 8.])
            local = np.array([1., .8, .5, .2, 0., -.01])
            np.savez(size_dir / "autocorrelation_L=26_m_index=0000.npz",
                     L=26, m=0., temperatures=[.1], imaginary_times=tau[:, None],
                     local_imaginary_time=local[:, None],
                     average_imaginary_time=local[:, None] / 26)
            default_fig, expected_fits, _ = plot_autocorrelation(directory)
            plt.close(default_fig)
            for xscale in ("log10", "linear"):
                for yscale in ("log10", "linear"):
                    with self.subTest(xscale=xscale, yscale=yscale):
                        fig, fits, _ = plot_autocorrelation(directory, xscale=xscale, yscale=yscale)
                        self.assertEqual(fits, expected_fits)
                        for ax, factor in zip(fig.axes, (1, 26)):
                            self.assertEqual(ax.get_xscale(), "log" if xscale == "log10" else "linear")
                            self.assertEqual(ax.get_yscale(), "log" if yscale == "log10" else "linear")
                            line = ax.lines[0]
                            np.testing.assert_array_equal(line.get_xdata(), tau)
                            np.testing.assert_array_equal(line.get_ydata().data, local / factor)
                            mask = ((tau <= 0) & (xscale == "log10")) | ((local <= 0) & (yscale == "log10"))
                            np.testing.assert_array_equal(np.ma.getmaskarray(line.get_ydata()), mask)
                            np.testing.assert_allclose(ax.get_xlim(), [.1 if xscale == "log10" else 0., 8.])
                            if yscale == "linear":
                                self.assertLess(ax.get_ylim()[0], local.min() / factor)
                                self.assertLess(ax.get_ylim()[1], 1.1 / factor)
                            else:
                                positive = np.concatenate([np.ma.compressed(curve.get_ydata())
                                                           for curve in ax.lines])
                                self.assertTrue(positive.min() / 2 < ax.get_ylim()[0] < positive.min())
                                self.assertTrue(positive.max() < ax.get_ylim()[1] < 2 * positive.max())
                        fig.canvas.draw()
                        plt.close(fig)
            for scales in ({"xscale": "invalid"}, {"yscale": "invalid"}):
                with self.assertRaisesRegex(ValueError, "xscale and yscale"):
                    plot_autocorrelation(directory, **scales)

    def test_matching_uses_saved_values_and_each_files_column(self):
        self.addCleanup(plt.close, "all")
        with tempfile.TemporaryDirectory() as directory, \
             patch("pxp_model.plot_pxp_autocorrelation.M_INDICES", (0, 1)):
            size_dir = Path(directory) / "L=12"
            size_dir.mkdir()
            saved_T = np.nextafter(.1, np.inf)
            tau = np.array([.1, 1., 10.])
            for index, temperatures in enumerate(([.5, saved_T], [saved_T, .5])):
                times = np.column_stack([tau / T for T in temperatures])
                local = np.exp(-times)
                np.savez(size_dir / f"autocorrelation_L=12_m_index={index:04d}.npz",
                         L=12, m=float(index), temperatures=temperatures,
                         imaginary_times=times, local_imaginary_time=local,
                         average_imaginary_time=local / 12)
            fig, fits, _ = plot_autocorrelation(directory, L=12, T=.1)
            self.assertEqual({(fit["m"], fit["T_index"], fit["T"]) for fit in fits},
                             {(0., 1, saved_T), (1., 0, saved_T)})
            for line in fig.axes[0].lines[:2]:
                np.testing.assert_array_equal(line.get_xdata(), tau / saved_T)
                np.testing.assert_allclose(line.get_ydata(), np.exp(-tau / saved_T))

    def test_index_takes_precedence_over_temperature_in_api_and_cli(self):
        self.addCleanup(plt.close, "all")
        with tempfile.TemporaryDirectory() as directory, \
             patch("pxp_model.plot_pxp_autocorrelation.M_INDICES", (0,)):
            size_dir = Path(directory) / "L=12"
            size_dir.mkdir()
            temperatures = [.5, 0., 1.]
            tau = np.array([.1, 1., 10.])
            times = np.column_stack([tau / (1 + T) for T in temperatures])
            local = np.exp(-times)
            np.savez(size_dir / "autocorrelation_L=12_m_index=0000.npz",
                     L=12, m=0., temperatures=temperatures, imaginary_times=times,
                     local_imaginary_time=local, average_imaginary_time=local / 12)
            for T, column in ((None, 0), (.1, 0), (-1., 1), (np.nan, 2), (0., 2)):
                with self.subTest(T=T, column=column):
                    fig, fits, _ = plot_autocorrelation(directory, L=12, T=T, T_index=column)
                    self.assertEqual({(fit["T_index"], fit["T"]) for fit in fits},
                                     {(column, temperatures[column])})
                    np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), times[:, column])
                    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), local[:, column])
                    plt.close(fig)
            for column, message in ((-1, "must be >= 0"), (3, "out of range")):
                with self.subTest(column=column), self.assertRaisesRegex(ValueError, message):
                    plot_autocorrelation(directory, L=12, T=.5, T_index=column)
            output_dir = Path(directory) / "figures"
            for selectors in (["--T", ".5", "--T_index", "1"],
                              ["--T_index", "1", "--T", ".5"]):
                with patch("sys.argv", ["plot_pxp_autocorrelation.py", "--data-dir", directory,
                                        "--L", "12", *selectors, "--output-dir", str(output_dir)]):
                    main()
                self.assertTrue((output_dir / "pxp_autocorrelation_T=0_L=12.png").is_file())
                with (output_dir / "pxp_autocorrelation_fits_T=0_L=12.csv").open(
                        newline="", encoding="utf-8") as stream:
                    self.assertEqual({(row["T_index"], row["T"]) for row in csv.DictReader(stream)},
                                     {("1", "0.0")})

    def test_disabled_fitting_keeps_data_without_calling_models(self):
        self.addCleanup(plt.close, "all")
        with tempfile.TemporaryDirectory() as directory, \
             patch("pxp_model.plot_pxp_autocorrelation.M_INDICES", (0,)), \
             patch("pxp_model.plot_pxp_autocorrelation.fit_decay_models") as fit:
            size_dir = Path(directory) / "L=12"
            size_dir.mkdir()
            tau = np.array([.1, 1.])
            local = np.exp(-tau)
            np.savez(size_dir / "autocorrelation_L=12_m_index=0000.npz",
                     L=12, m=0., temperatures=[.5], imaginary_times=tau[:, None],
                     local_imaginary_time=local[:, None],
                     average_imaginary_time=local[:, None] / 12)
            fig, fits, temperature = plot_autocorrelation(directory, L=12, fitting=False)
            fit.assert_not_called()
            self.assertEqual(fits, [])
            self.assertEqual(temperature, .5)
            for ax, factor in zip(fig.axes, (1, 12)):
                self.assertEqual(len(ax.lines), 1)
                self.assertEqual(len(ax.texts), 0)
                self.assertEqual(ax.lines[0].get_linestyle(), "-")
                np.testing.assert_array_equal(ax.lines[0].get_xdata(), tau)
                np.testing.assert_allclose(ax.lines[0].get_ydata(), local / factor)

    def test_cli_fitting_switch_controls_csv_output(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch("pxp_model.plot_pxp_autocorrelation.M_INDICES", (0,)):
            size_dir = Path(directory) / "L=12"
            size_dir.mkdir()
            times = np.array([[.1, .2], [1., 2.], [10., 20.]])
            local = np.exp(-times)
            np.savez(size_dir / "autocorrelation_L=12_m_index=0000.npz",
                     L=12, m=0., temperatures=[.5, 0.], imaginary_times=times,
                     local_imaginary_time=local, average_imaginary_time=local / 12)
            cases = (("true", ["--T", ".50000000001"], .5),
                     ("false", ["--T", ".50000000001"], .5),
                     ("false", ["--T", ".5", "--T_index", "1"], 0.),
                     ("false", [], .5))
            for index, (fitting, selectors, temperature) in enumerate(cases):
                output_dir = Path(directory) / f"figures_{index}"
                with self.subTest(fitting=fitting, selectors=selectors), \
                     patch("sys.argv", ["plot_pxp_autocorrelation.py", "--data-dir", directory,
                                        "--L", "12", *selectors, "--fitting", fitting,
                                        "--output-dir", str(output_dir)]):
                    main()
                    output = output_dir / f"pxp_autocorrelation_T={temperature:g}_L=12.png"
                    self.assertTrue(output.is_file())
                    fit_output = output_dir / f"pxp_autocorrelation_fits_T={temperature:g}_L=12.csv"
                    self.assertEqual(fit_output.is_file(), fitting == "true")
                    if fitting == "true":
                        with fit_output.open(newline="", encoding="utf-8") as stream:
                            records = list(csv.DictReader(stream))
                        self.assertEqual({row["model"] for row in records}, {"cosh"})
                        self.assertEqual(len(records), 2)
            with patch("sys.argv", ["plot_pxp_autocorrelation.py", "--fitting", "invalid"]), \
                 patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)

    def test_invalid_missing_and_ambiguous_temperatures_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            size_dir = Path(directory) / "L=12"
            size_dir.mkdir()
            for T, temperatures, message in (
                (-1., [.1], "T must be >= 0"),
                (np.nan, [.1], "T must be >= 0"),
                (.2, [.1, .5], "No saved temperature matches"),
                (.1, [.1, .1 + 5e-12], "matches multiple"),
                (0., [0., 0.], "matches multiple"),
                (0., [1e-14], "No saved temperature matches"),
                (None, [], "nonempty"),
                (.1, [], "nonempty"),
            ):
                np.savez(size_dir / "autocorrelation_L=12_m_index=0000.npz",
                         L=12, temperatures=temperatures)
                with self.subTest(T=T, temperatures=temperatures), \
                     self.assertRaisesRegex(ValueError, message):
                    plot_autocorrelation(directory, L=12, T=T)


if __name__ == "__main__":
    unittest.main()
