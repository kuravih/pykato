import os
import unittest

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

from pykato.apre import Analysis, MaskObject, MeasurementFile, PVqSettings, Result, SurfaceStats, ZernikeFit
from pykato.plotfunction.preset import Imshow_Colorbar_Preset, monkeypatch_Axes_mask_image


class TestApre(unittest.TestCase):
    # pylint: disable=missing-class-docstring

    mf: MeasurementFile
    stats: SurfaceStats
    zernike: ZernikeFit
    mask: MaskObject

    @classmethod
    def setUpClass(cls):
        cls.mf = MeasurementFile.load(os.getcwd() + "/tests/data/32_avg.rvl")
        cls.mask = MaskObject.load(os.getcwd() + "/tests/data/masks.mask")
        assert cls.mf.stats is not None and cls.mf.zernike is not None, "analysis results missing from rvl file"
        cls.stats, cls.zernike = cls.mf.stats, cls.mf.zernike

    def test_MeasurementFile(self):
        self.assertIsInstance(self.mf, MeasurementFile, "rvl file could not be parsed")
        self.assertIsInstance(self.mf.main, Result)
        self.assertIsInstance(self.mf.root, Analysis)
        self.assertEqual(self.mf.wavelength, 632.8)
        self.assertEqual(self.mf.pixel_size, 0.0069)

    def test_Result(self):
        result = self.mf.main
        self.assertEqual(result.data.shape, (1, 1224, 1024))
        self.assertEqual(result.mask.shape, result.phase.shape)
        self.assertEqual(set(np.unique(result.mask).tolist()), {0, 128})
        self.assertTrue(np.array_equal(result.valid(), result.valid(self.mf.root.maskbits)))
        self.assertEqual(len(result.extent()), 4)

    def test_analysis_results(self):
        self.assertIsInstance(self.stats, SurfaceStats)
        self.assertIsInstance(self.zernike, ZernikeFit)
        self.assertIsInstance(self.mf.pvq, PVqSettings)
        self.assertEqual(self.zernike.num_terms, 36)
        self.assertEqual(len(self.zernike.removed_terms), 36)

    def test_MaskObject_parse(self):
        self.assertEqual(self.mask.type, "maskxor")
        self.assertEqual(self.mask.translation, (468.491, 660.177))
        self.assertEqual([(c.type, c.inverted, float(c.params["radius"])) for c in self.mask.children], [("circle", True, 497.826), ("circle", False, 76.5217)])

    def test_result_mask_object(self):
        # result masks hold only the empty default; the applied mask lives on the analysis that uses it
        mask_object = self.mf.main.mask_object
        assert mask_object is not None
        self.assertTrue(mask_object.is_empty)
        self.assertFalse(mask_object.masked(self.mf.main.mask.shape).any())

    def test_rvl_mask_matches_mask_file(self):
        shape = self.mf.main.mask.shape
        rvl_mask = self.mf.masks["aox::ZernikeFitAnalysis/removedsurface/mask"]
        self.assertTrue(np.array_equal(rvl_mask.masked(shape), self.mask.masked(shape)))

    def test_mask_reproduces_reveal_stats(self):
        valid = self.mf.main.valid() & ~self.mask.masked(self.mf.main.mask.shape)
        ys, xs = np.nonzero(valid)
        self.assertEqual((xs.min(), xs.max()), self.stats.x_range)
        self.assertEqual((ys.min(), ys.max()), self.stats.y_range)
        # Reveal's exact edge rasterisation is unknown; the pixel count agrees to within 0.01 %
        self.assertLess(abs(int(valid.sum()) - self.stats.num_valid_points), 1e-4 * self.stats.num_valid_points)
        # the Zernike unit circle is the outer mask circle
        self.assertAlmostEqual(self.zernike.data_diameter, 2 * float(self.mask.children[0].params["radius"]), places=2)
        np.testing.assert_allclose(self.zernike.unit_circle_center, self.mask.translation, atol=1e-2)

    def test_units(self):
        z = self.mf.main.z
        self.assertEqual(z.data_units["length"], "fr")
        self.assertAlmostEqual(z.length_scale, self.mf.wavelength * 1e-9 / 4)  # 1 fr = λ/4
        self.assertAlmostEqual(self.mf.main.x.length_scale * 1e3, self.mf.pixel_size)  # pixel size in mm

    def test_remove_terms(self):
        residual = self.mf.remove_terms()  # piston, tilt, power removed, nm
        self.assertTrue(np.array_equal(~np.isnan(residual), self.mf.fit_mask()))
        fr = self.mf.main.z.length_scale * 1e9  # nm per fringe; REVEAL's stats are in fringes
        self.assertAlmostEqual(np.nanstd(residual) / fr, self.stats.rms, places=4)
        self.assertAlmostEqual((np.nanmax(residual) - np.nanmin(residual)) / fr, self.stats.pv, delta=0.01 * self.stats.pv)  # edge pixels differ slightly
        self.assertAlmostEqual(np.nanmean(residual), 0.0, places=6)
        # removing nothing leaves the input phase in nm
        raw = self.mf.remove_terms(piston=False, tilt=False, power=False)
        np.testing.assert_allclose(raw[self.mf.fit_mask()], self.mf.main.phase[self.mf.fit_mask()] * fr, rtol=1e-6)

    def test_plot_rvl(self):
        result = self.mf.main
        aperture_masked = self.mf.masks["aox::ZernikeFitAnalysis/removedsurface/mask"].masked(result.mask.shape)
        # tip / tilt / focus (and piston) fitted inside the aperture and removed from all valid pixels; invalid data -> NaN -> axes facecolor
        surface = self.mf.remove_terms(crop=False)

        imshow_colorbar_preset = Imshow_Colorbar_Preset(surface)
        imshow_colorbar_preset.get_imshow_axes().set_facecolor("black")
        imshow_colorbar_preset.get_image().set_clim(np.nanmin(surface[~aperture_masked]), np.nanmax(surface[~aperture_masked]))
        imshow_colorbar_preset.get_cbar_axes().set_title("nm", size=8)

        # darken the pixels excluded by the Zernike Fit aperture mask
        monkeypatch_Axes_mask_image(imshow_colorbar_preset.get_imshow_axes(), np.zeros_like(surface, dtype=np.float64))
        imshow_colorbar_preset.get_imshow_axes().get_mask().set_cmap("Greys_r")  # 0 → black
        imshow_colorbar_preset.get_imshow_axes().get_mask().set_alpha(0.5 * aperture_masked.astype(np.float64))

        # physical axes in mm; the images use origin="upper" (row 0 drawn at the extent's top), so bottom/top are swapped
        left, right, bottom, top = result.extent(self.mf.pixel_size)
        imshow_colorbar_preset.get_image().set_extent((left, right, top, bottom))
        imshow_colorbar_preset.get_imshow_axes().get_mask().set_extent((left, right, top, bottom))
        imshow_colorbar_preset.get_imshow_axes().invert_yaxis()  # after set_extent, which resets the axis limits: row 0 at the bottom
        imshow_colorbar_preset.get_imshow_axes().set_xlabel("mm", size=8)
        imshow_colorbar_preset.get_imshow_axes().set_ylabel("mm", size=8)

        nm = result.z.length_scale * 1e9  # nm per data unit (fringe)
        in_aperture = surface[~aperture_masked & ~np.isnan(surface)]
        stat_text = f"ptv : {np.ptp(in_aperture):6.2f} nm\nrms : {np.std(in_aperture):6.2f} nm"

        zi = self.zernike.input_zernike  # REVEAL's Zernike Fit coefficients before term removal, in fringes
        astig_0, astig_45 = zi.astigmatism_0_45
        coma_x, coma_y = zi.coma_xy
        zern_text = "\n".join(f"{label:<9}: {value * nm:6.2f} nm" for label, value in (("defocus", zi.power), ("astig 0", astig_0), ("astig 45", astig_45), ("coma x", coma_x), ("coma y", coma_y)))

        imshow_colorbar_preset.get_imshow_axes().text(0.975, 0.975, stat_text, fontfamily="monospace", horizontalalignment="right", verticalalignment="top", size=8, bbox=dict(boxstyle="round", facecolor="white", pad=0.25, linewidth=0.75), transform=imshow_colorbar_preset.get_imshow_axes().transAxes)

        imshow_colorbar_preset.get_imshow_axes().text(0.975, 0.025, zern_text, fontfamily="monospace", horizontalalignment="right", verticalalignment="bottom", size=8, bbox=dict(boxstyle="round", facecolor="white", pad=0.25, linewidth=0.75, alpha=0.5), transform=imshow_colorbar_preset.get_imshow_axes().transAxes)

        self.assertIsInstance(imshow_colorbar_preset, Figure, "Figure not created by preset.Imshow_Colorbar_Preset")
        self.assertIsInstance(imshow_colorbar_preset.get_imshow_axes(), Axes, "Imshow Axes not available in Figure created by preset.Imshow_Colorbar_Preset")
        self.assertIsInstance(imshow_colorbar_preset.get_image(), AxesImage, "Imshow AxesImage not available in Figure created by preset.Imshow_Colorbar_Preset")
        os.makedirs("tests/output", exist_ok=True)
        imshow_colorbar_preset.savefig("tests/output/test_apre_plot_rvl.png")
