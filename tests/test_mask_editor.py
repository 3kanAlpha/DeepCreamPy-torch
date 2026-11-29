import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication, QComboBox

from decensor import Decensor
from main import MainWindow
from mask_detect import (
  ColorDetectionParams,
  DetectionParams,
  apply_mask_to_image,
  detect_censor_in_rect,
  detect_color_connected,
  detect_color_in_rect,
  rgb_to_lab,
  sample_color_at,
)
from mask_editor import (
  TOOL_AUTO_DETECT,
  TOOL_BRUSH,
  TOOL_COLOR_DETECT,
  TOOL_ERASER,
  TOOL_RECT_FILL,
  MaskEditorWindow,
  pil_to_qpixmap,
  qimage_to_pil,
)


class StubModel:
  batch_size = 4

  def predict(self, image, original, mask):
    # Return a constant gray prediction in [-1, 1] so restored pixels differ visibly.
    return np.zeros_like(original, dtype=np.float32)


class MaskDetectTests(unittest.TestCase):
  def test_black_bar_detected_and_saturated_dark_rejected(self):
    rgb = np.full((100, 120, 3), (235, 200, 185), dtype=np.uint8)
    # 10px tall black bar
    rgb[40:50, 20:90] = (10, 10, 12)
    # Dark saturated navy region (should be rejected by max_saturation)
    rgb[65:75, 20:90] = (5, 10, 95)

    rect, roi = detect_censor_in_rect(
      rgb,
      (10, 30, 100, 85),
      DetectionParams(
        mode="black",
        black_threshold=50,
        max_saturation=30,
        min_thickness=3,
        dilation=0,
      ),
    )
    self.assertEqual(rect, (10, 30, 100, 85))
    # Inside black bar (relative y=10..20, x=10..80)
    self.assertTrue(roi[10:20, 10:80].all())
    # Saturated dark blue must remain unmarked
    self.assertFalse(roi[35:45, 10:80].any())

  def test_white_bar_detected_and_thin_lineart_filtered(self):
    rgb = np.full((100, 100, 3), (180, 140, 120), dtype=np.uint8)
    # 8px thick white bar
    rgb[20:28, 15:85] = (250, 248, 252)
    # 2px thin black anime lineart
    rgb[50:52, 10:90] = (5, 5, 5)
    # 8px thick black bar
    rgb[70:78, 15:85] = (8, 8, 8)

    # White mode finds only white bar
    _, white_roi = detect_censor_in_rect(
      rgb,
      (0, 0, 100, 100),
      DetectionParams(mode="white", white_threshold=230, min_thickness=3, dilation=0),
    )
    self.assertTrue(white_roi[20:28, 15:85].all())
    self.assertFalse(white_roi[70:78, 15:85].any())

    # Both mode with min_thickness=3 finds thick black & white bars, ignores 2px lineart
    _, both_roi = detect_censor_in_rect(
      rgb,
      (0, 0, 100, 100),
      DetectionParams(
        mode="both",
        black_threshold=45,
        white_threshold=230,
        min_thickness=3,
        dilation=0,
      ),
    )
    self.assertTrue(both_roi[20:28, 15:85].all())
    self.assertTrue(both_roi[70:78, 15:85].all())
    self.assertFalse(both_roi[50:52, 10:90].any())

    # Disabling lineart filter (min_thickness=0) keeps the 2px line
    _, raw_roi = detect_censor_in_rect(
      rgb,
      (0, 0, 100, 100),
      DetectionParams(mode="black", black_threshold=45, min_thickness=0, dilation=0),
    )
    self.assertTrue(raw_roi[50:52, 10:90].all())

  def test_thin_black_line_adjacent_to_white_bar_still_filtered_in_both_mode(self):
    rgb = np.full((60, 60, 3), (170, 130, 120), dtype=np.uint8)
    # Thick white bar
    rgb[20:30, 10:50] = (250, 250, 250)
    # 1px black outline immediately adjacent to white bar
    rgb[19, 10:50] = (0, 0, 0)

    _, roi = detect_censor_in_rect(
      rgb,
      (0, 0, 60, 60),
      DetectionParams(mode="both", min_thickness=3, dilation=0),
    )
    self.assertTrue(roi[20:30, 10:50].all())
    self.assertFalse(roi[19, 10:50].any())

  def test_dilation_and_rect_boundary_preservation(self):
    rgb = np.full((80, 80, 3), (200, 170, 150), dtype=np.uint8)
    # Black bar crossing the selection rectangle's left edge
    rgb[30:40, 0:50] = (0, 0, 0)

    _, roi = detect_censor_in_rect(
      rgb,
      (20, 20, 60, 50),
      DetectionParams(mode="black", min_thickness=4, dilation=2),
    )
    # Left edge of ROI (x=20 in image -> col 0 in ROI) must remain detected
    self.assertTrue(roi[10:20, 0:30].all())
    # Dilation extends 2px beyond bar edge (up to col 31, rows 8..21)
    self.assertTrue(roi[8, 10])
    self.assertTrue(roi[21, 10])
    self.assertTrue(roi[15, 31])

  def test_apply_mask_to_image_preserves_alpha(self):
    rgba = np.full((20, 24, 4), (100, 120, 140, 200), dtype=np.uint8)
    rgba[5:10, 6:12, 3] = 77
    img = Image.fromarray(rgba, mode="RGBA")
    mask = np.zeros((20, 24), dtype=bool)
    mask[5:10, 6:12] = True

    masked = apply_mask_to_image(img, mask, (0, 255, 0))
    self.assertEqual(masked.mode, "RGBA")
    out = np.asarray(masked)
    self.assertTrue((out[mask, :3] == (0, 255, 0)).all())
    self.assertTrue((out[mask, 3] == 77).all())
    self.assertTrue((out[~mask, :3] == (100, 120, 140)).all())

  def test_rgb_to_lab_and_center_anchored_sampling(self):
    rgb = np.full((20, 20, 3), (235, 195, 180), dtype=np.uint8)
    # Pink bar starting at x=10
    rgb[5:15, 10:18] = (230, 80, 160)
    lab = rgb_to_lab(rgb)
    # Clicking directly on the bar's left border (x=10, y=10) must not blend skin color in.
    seed = sample_color_at(rgb, 10, 10, lab_array=lab)
    self.assertEqual(seed.rgb, (230, 80, 160))

    bw = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    bw_lab = rgb_to_lab(bw)
    self.assertAlmostEqual(float(bw_lab[0, 0, 0]), 0.0, delta=0.5)
    self.assertAlmostEqual(float(bw_lab[0, 1, 0]), 100.0, delta=0.5)

  def test_colored_bar_connected_excludes_disconnected_same_color(self):
    rgb = np.full((100, 120, 3), (235, 200, 185), dtype=np.uint8)
    # Two separate pink bars
    rgb[20:32, 15:65] = (225, 110, 175)
    rgb[60:72, 15:65] = (225, 110, 175)
    lab = rgb_to_lab(rgb)
    seed = sample_color_at(rgb, 30, 25, lab_array=lab)

    rect, roi = detect_color_connected(
      rgb,
      [seed],
      ColorDetectionParams(
        tolerance=18.0, edge_sensitivity=45, fill_gaps=0, min_thickness=3, dilation=0
      ),
      lab_array=lab,
    )
    self.assertEqual(rect, (15, 20, 65, 32))
    self.assertTrue(roi.all())

  def test_semitransparent_bar_edge_stopping_prevents_leak(self):
    # Skin background with 50% white semi-transparent bar (sharp ~12.8 Delta-E step edge)
    skin = np.array([240, 200, 185], dtype=np.float32)
    bar_color = np.array([255, 255, 255], dtype=np.float32)
    rgb = np.tile(skin.astype(np.uint8), (80, 100, 1))
    alpha = 0.50
    blended = np.rint(alpha * bar_color + (1.0 - alpha) * skin).astype(np.uint8)
    rgb[30:45, 20:80] = blended
    lab = rgb_to_lab(rgb)
    seed = sample_color_at(rgb, 40, 37, lab_array=lab)

    # High tolerance without edge stopping leaks into surrounding skin
    rect_leak, _ = detect_color_connected(
      rgb,
      [seed],
      ColorDetectionParams(
        tolerance=25.0, edge_sensitivity=0, fill_gaps=0, min_thickness=0, dilation=0
      ),
      lab_array=lab,
    )
    self.assertEqual(rect_leak, (0, 0, 100, 80))

    # Same high tolerance WITH edge stopping stays strictly inside the sharp-edged bar
    rect_clean, roi_clean = detect_color_connected(
      rgb,
      [seed],
      ColorDetectionParams(
        tolerance=25.0, edge_sensitivity=70, fill_gaps=0, min_thickness=0, dilation=0
      ),
      lab_array=lab,
    )
    self.assertEqual(rect_clean, (20, 30, 80, 45))
    self.assertTrue(roi_clean.all())

  def test_semitransparent_bar_multiseed_and_fill_gaps_bridges_lineart(self):
    # Semi-transparent light-gray bar over skin, split in half by a 2px dark lineart stroke
    rgb = np.full((80, 100, 3), (235, 195, 180), dtype=np.uint8)
    # Left half over light skin (tinted light pink-gray)
    rgb[30:44, 15:48] = (205, 192, 188)
    # 2px dark lineart bleeding through the semi-transparent bar
    rgb[30:44, 48:50] = (90, 85, 85)
    # Right half over shaded skin (slightly darker gray-pink)
    rgb[30:44, 50:85] = (182, 168, 165)
    lab = rgb_to_lab(rgb)

    seed_left = sample_color_at(rgb, 25, 37, lab_array=lab)
    seed_right = sample_color_at(rgb, 70, 37, lab_array=lab)
    rect, roi = detect_color_connected(
      rgb,
      [seed_left, seed_right],
      ColorDetectionParams(
        tolerance=14.0, edge_sensitivity=50, fill_gaps=2, min_thickness=3, dilation=0
      ),
      lab_array=lab,
    )
    self.assertEqual(rect, (15, 30, 85, 44))
    # Entire bar, including the 2px interior lineart gap (relative cols 33..35), is sealed
    self.assertTrue(roi.all())

  def test_color_in_rect_detects_all_matching_colored_bars_and_filters_thin_lines(self):
    rgb = np.full((100, 120, 3), (235, 200, 185), dtype=np.uint8)
    # Two thick cyan bars + one 2px thin cyan line
    rgb[15:25, 20:90] = (90, 195, 220)
    rgb[45:47, 20:90] = (90, 195, 220)
    rgb[65:75, 20:90] = (92, 192, 218)
    lab = rgb_to_lab(rgb)
    seed = sample_color_at(rgb, 40, 20, lab_array=lab)

    # Empty seeds returns an all-False mask of matching rect shape
    empty_rect, empty_roi = detect_color_in_rect(
      rgb, (10, 10, 100, 85), [], ColorDetectionParams(scope="rect"), lab_array=lab
    )
    self.assertEqual(empty_rect, (10, 10, 100, 85))
    self.assertEqual(empty_roi.shape, (75, 90))
    self.assertFalse(empty_roi.any())

    rect, roi = detect_color_in_rect(
      rgb,
      (10, 10, 100, 85),
      [seed],
      ColorDetectionParams(
        scope="rect", tolerance=15.0, fill_gaps=0, min_thickness=3, dilation=0
      ),
      lab_array=lab,
    )
    self.assertEqual(rect, (10, 10, 100, 85))
    self.assertTrue(roi[5:15, 10:80].all())
    self.assertTrue(roi[55:65, 10:80].all())
    # Thin 2px line filtered out by min_thickness=3
    self.assertFalse(roi[35:37, 10:80].any())


class SingleImageDecensorTests(unittest.TestCase):
  def test_single_image_saves_overwrites_and_keeps_input_dir(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = Path(tmp)
      in_dir = tmp_path / "in"
      out_dir = tmp_path / "out"
      in_dir.mkdir()
      out_dir.mkdir()
      sentinel = in_dir / "keep_me.png"
      Image.new("RGB", (16, 16), (10, 20, 30)).save(sentinel)

      with patch.object(sys, "argv", [sys.argv[0]]):
        decensor = Decensor()
      decensor.decensor_input_path = str(in_dir)
      decensor.decensor_output_path = str(out_dir)
      decensor.clean_up_input_dirs = True
      decensor.model = StubModel()
      decensor.loaded_config = (
        decensor.model_name,
        decensor.is_mosaic,
        decensor.bar_weights,
      )
      decensor.variations = 2

      ori = Image.new("RGB", (64, 64), (210, 180, 160))
      mask = np.zeros((64, 64), dtype=bool)
      mask[20:30, 20:40] = True
      colored = apply_mask_to_image(ori, mask)

      with contextlib.redirect_stdout(io.StringIO()):
        results, paths = decensor.decensor_single_image(ori, colored, "sample")

      self.assertEqual(len(results), 2)
      self.assertEqual(len(paths), 2)
      self.assertTrue((out_dir / "sample 0.png").is_file())
      self.assertTrue((out_dir / "sample 1.png").is_file())
      # Single-image decensor must never delete files in decensor_input
      self.assertTrue(sentinel.is_file())

      # Re-running with same stem overwrites rather than creating duplicate files
      with contextlib.redirect_stdout(io.StringIO()):
        decensor.decensor_single_image(ori, colored, "sample")
      self.assertEqual(
        sorted(p.name for p in out_dir.iterdir()), ["sample 0.png", "sample 1.png"]
      )

  def test_single_image_empty_mask_raises_in_bar_mode(self):
    with tempfile.TemporaryDirectory() as tmp:
      with patch.object(sys, "argv", [sys.argv[0]]):
        decensor = Decensor()
      decensor.decensor_output_path = tmp
      decensor.model = StubModel()
      decensor.loaded_config = (
        decensor.model_name,
        decensor.is_mosaic,
        decensor.bar_weights,
      )
      decensor.is_mosaic = False

      clean = Image.new("RGB", (48, 48), (120, 130, 140))
      with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
        decensor.decensor_single_image(clean, clean, "empty")


class MaskEditorGuiTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.app = QApplication.instance() or QApplication([])

  def test_qimage_pil_roundtrip(self):
    arr = np.zeros((24, 32, 3), dtype=np.uint8)
    arr[:, :, 0] = 200
    arr[:, :, 1] = 100
    arr[:, :, 2] = 50
    img = Image.fromarray(arr, mode="RGB")
    qimg = pil_to_qpixmap(img).toImage()
    roundtripped = qimage_to_pil(qimg)
    self.assertEqual(roundtripped.mode, "RGB")
    self.assertTrue(np.array_equal(np.asarray(roundtripped), arr))

  def test_auto_detect_live_tuning_commit_undo_redo(self):
    editor = MaskEditorWindow(
      {"is_mosaic": False, "model_name": "pepsi", "use_tta": True, "variations": 1}
    )
    arr = np.full((80, 80, 3), (220, 190, 175), dtype=np.uint8)
    arr[25:35, 20:60] = (20, 20, 20)
    img = Image.fromarray(arr, mode="RGB")
    editor._set_loaded_image(img, "test_img", source_path=None)

    # Trigger auto-detect in rectangle -> pending preview created
    editor._run_auto_detect((10, 15, 70, 45))
    self.assertTrue(editor.canvas.has_pending())
    self.assertFalse(editor.canvas.mask.any())
    initial_pending_count = int(editor.canvas.pending_mask.sum())
    self.assertGreater(initial_pending_count, 0)

    # Adjust dilation slider -> pending mask updates live
    editor.dilationSlider.setValue(4)
    dilated_count = int(editor.canvas.pending_mask.sum())
    self.assertGreater(dilated_count, initial_pending_count)

    # Commit pending -> committed into mask, undoable
    editor._commit_pending()
    self.assertFalse(editor.canvas.has_pending())
    self.assertEqual(int(editor.canvas.mask.sum()), dilated_count)
    self.assertTrue(editor.canvas.can_undo())

    # Undo restores empty mask; redo brings it back
    editor._undo()
    self.assertFalse(editor.canvas.mask.any())
    self.assertTrue(editor.canvas.can_redo())
    editor._redo()
    self.assertEqual(int(editor.canvas.mask.sum()), dilated_count)

    # Brush & eraser mutate mask cleanly
    editor._select_tool(TOOL_BRUSH)
    editor.canvas.set_brush_size(8)
    editor.canvas._paint_capsule(QPointF(5, 5), QPointF(15, 5), True)
    self.assertTrue(editor.canvas.mask[5, 10])
    editor._select_tool(TOOL_ERASER)
    editor.canvas._paint_capsule(QPointF(5, 5), QPointF(15, 5), False)
    self.assertFalse(editor.canvas.mask[5, 10])

    # Result view switching
    res0 = Image.new("RGB", (80, 80), (100, 100, 100))
    res1 = Image.new("RGB", (80, 80), (150, 150, 150))
    editor.on_decensor_succeeded(
      [res0, res1], ["out/test_img 0.png", "out/test_img 1.png"]
    )
    self.assertEqual(editor.canvas.view_mode, "result")
    self.assertEqual(editor.variationCombo.count(), 2)
    self.assertTrue(editor.compareButton.isEnabled())
    editor.close()

  def test_main_window_two_way_settings_sync_and_mosaic_tool_switch(self):
    import model

    with (
      patch.object(MainWindow, "load_model", lambda self: None),
      patch.object(sys, "argv", [sys.argv[0]]),
      patch.object(model, "LAMA_WEIGHTS_PATH", Path(__file__)),
    ):
      win = MainWindow()
      win.openMaskEditor()
      editor = win.maskEditorWindow
      self.assertIsNotNone(editor)
      self.assertEqual(editor.canvas.tool, TOOL_AUTO_DETECT)
      self.assertTrue(win.lamaModelButton.isEnabled())
      self.assertTrue(editor.lamaRadio.isEnabled())

      # Switch to Mosaic in MainWindow -> syncs to editor & switches tool to Rect Fill
      win.mosaicButton.setChecked(True)
      self.assertTrue(editor.mosaicRadio.isChecked())
      self.assertFalse(editor.lamaRadio.isEnabled())
      self.assertEqual(editor.canvas.tool, TOOL_RECT_FILL)

      # Switch back to Bar + LaMa + 4 variations in Editor -> syncs back to MainWindow
      editor.barRadio.setChecked(True)
      self.assertEqual(editor.canvas.tool, TOOL_AUTO_DETECT)
      editor.lamaRadio.setChecked(True)
      editor.variationsCombo.setCurrentText("4")

      self.assertTrue(win.barButton.isChecked())
      self.assertTrue(win.lamaModelButton.isChecked())
      self.assertFalse(win.ttaCheckbox.isEnabled())
      self.assertEqual(win.get_decensor_settings()["variations"], 4)

      win.close()

  def test_lama_disabled_with_guidance_when_weights_missing(self):
    import model

    missing_weights = Path(__file__).parent / "nonexistent_lama_inpaint.pt"
    with (
      patch.object(MainWindow, "load_model", lambda self: None),
      patch.object(sys, "argv", [sys.argv[0]]),
      patch.object(model, "LAMA_WEIGHTS_PATH", missing_weights),
    ):
      win = MainWindow()
      self.assertFalse(win.lamaModelButton.isEnabled())
      self.assertIn(str(missing_weights), win.lamaModelButton.toolTip())

      win.openMaskEditor()
      editor = win.maskEditorWindow
      self.assertIsNotNone(editor)
      self.assertFalse(editor.lamaRadio.isEnabled())
      self.assertIn(str(missing_weights), editor.lamaRadio.toolTip())

      # Toggling Mosaic -> Bar must keep LaMa disabled while weights are absent
      win.mosaicButton.setChecked(True)
      win.barButton.setChecked(True)
      self.assertFalse(win.lamaModelButton.isEnabled())
      self.assertFalse(editor.lamaRadio.isEnabled())
      self.assertEqual(win.get_decensor_settings()["model_name"], "pepsi")
      self.assertEqual(editor.get_decensor_settings()["model_name"], "pepsi")

      win.close()

  def test_anima_advanced_toggle_keeps_sidebar_width_stable_with_long_filenames(self):
    with patch("mask_editor.anima_availability", return_value=(True, "Anima ready")):
      editor = MaskEditorWindow(
        {"is_mosaic": False, "model_name": "anima", "use_tta": True, "variations": 1}
      )
      panel = editor.animaSettingsPanel
      self.assertTrue(editor.animaRadio.isChecked())
      scroll = editor.sidebarScroll
      self.assertEqual(
        scroll.horizontalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAlwaysOff
      )
      self.assertEqual(
        scroll.verticalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAlwaysOn
      )
      for combo in (panel.diffusionCombo, panel.controlnetCombo):
        self.assertEqual(
          combo.sizeAdjustPolicy(),
          QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon,
        )

      editor.show()
      self.app.processEvents()
      vp_width_collapsed = scroll.viewport().width()
      scroll_width_collapsed = scroll.width()

      # Expand advanced settings and record width with short filenames
      panel.advancedToggle.setChecked(True)
      self.app.processEvents()
      self.assertTrue(panel.isVisible())
      self.assertEqual(scroll.width(), scroll_width_collapsed)
      self.assertEqual(scroll.viewport().width(), vp_width_collapsed)

      panel._populate_combo(panel.diffusionCombo, [Path("short.safetensors")])
      panel._populate_combo(panel.controlnetCombo, [Path("short_cn.safetensors")])
      panel._update_file_combo_tooltips()
      self.app.processEvents()
      adv_min_short = panel.advancedContainer.minimumSizeHint().width()
      panel_min_short = panel.minimumSizeHint().width()
      container_w_short = scroll.widget().width()

      # Very long checkpoint filenames must not widen the panel or sidebar
      long_diff = "very-long-custom-anima-diffusion-checkpoint-name-v99.safetensors"
      long_ctrl = "very-long-custom-anima-lllite-inpainting-controlnet-v99.safetensors"
      panel._populate_combo(panel.diffusionCombo, [Path(long_diff)])
      panel._populate_combo(panel.controlnetCombo, [Path(long_ctrl)])
      panel._update_file_combo_tooltips()
      self.app.processEvents()

      self.assertTrue(panel.isVisible())
      self.assertEqual(panel.advancedContainer.minimumSizeHint().width(), adv_min_short)
      self.assertEqual(panel.minimumSizeHint().width(), panel_min_short)
      self.assertEqual(scroll.widget().width(), container_w_short)
      self.assertIn(long_diff, panel.diffusionCombo.toolTip())
      self.assertIn(long_ctrl, panel.controlnetCombo.toolTip())

      # Collapsing again preserves scroll & viewport width
      panel.advancedToggle.setChecked(False)
      self.app.processEvents()
      self.assertEqual(scroll.width(), scroll_width_collapsed)
      self.assertEqual(scroll.viewport().width(), vp_width_collapsed)

      editor.close()

  def test_long_filename_status_wraps_without_widening_sidebar(self):
    editor = MaskEditorWindow(
      {"is_mosaic": False, "model_name": "pepsi", "use_tta": True, "variations": 1}
    )
    editor.show()
    self.app.processEvents()

    scroll = editor.sidebarScroll
    container_w_initial = scroll.widget().width()
    container_min_initial = scroll.widget().minimumSizeHint().width()
    status_w_initial = editor.statusLabel.width()
    status_h_initial = editor.statusLabel.heightForWidth(status_w_initial)

    long_stem = "piyo_hiyo222-" + "1234567890" * 8
    img = Image.new("RGB", (64, 64), (120, 120, 120))
    editor._set_loaded_image(img, long_stem, source_path=Path(f"in/{long_stem}.png"))
    self.app.processEvents()
    self.assertEqual(scroll.widget().width(), container_w_initial)
    self.assertEqual(scroll.widget().minimumSizeHint().width(), container_min_initial)

    long_saved = f"decensor_output\\{long_stem} 0.png"
    editor.on_decensor_succeeded([img], [long_saved])
    self.app.processEvents()
    self.assertEqual(scroll.widget().width(), container_w_initial)
    self.assertEqual(scroll.widget().minimumSizeHint().width(), container_min_initial)
    self.assertIn(long_saved, editor.statusLabel.text())
    self.assertEqual(editor.statusLabel.toolTip(), editor.statusLabel.text())
    self.assertGreater(
      editor.statusLabel.heightForWidth(status_w_initial), status_h_initial
    )

    editor.close()

  def test_color_detect_connected_shift_add_right_click_pop_and_live_tuning(self):
    editor = MaskEditorWindow(
      {"is_mosaic": False, "model_name": "pepsi", "use_tta": True, "variations": 1}
    )
    editor.show()
    self.app.processEvents()
    initial_sidebar_w = editor.sidebarScroll.widget().width()

    arr = np.full((90, 100, 3), (235, 200, 185), dtype=np.uint8)
    # Bar 1 (pink) and Bar 2 (blue-gray)
    arr[15:27, 15:65] = (225, 110, 175)
    arr[55:67, 25:75] = (120, 145, 190)
    img = Image.fromarray(arr, mode="RGB")
    editor._set_loaded_image(img, "color_bars", source_path=None)

    # Switch to Color Detect tool -> sidebar switches cleanly without widening
    editor._select_tool(TOOL_COLOR_DETECT)
    self.app.processEvents()
    self.assertFalse(editor.bwDetectContainer.isVisible())
    self.assertTrue(editor.colorDetectContainer.isVisible())
    self.assertTrue(editor.colorEdgeSlider.isEnabled())
    self.assertEqual(editor.sidebarScroll.widget().width(), initial_sidebar_w)

    # Left-click bar 1 -> pending connected preview (no dashed box, 1 seed marker)
    editor._on_color_click_requested(30, 20, False)
    self.assertTrue(editor.canvas.has_pending())
    self.assertFalse(editor.canvas.pending_show_box)
    self.assertEqual(editor.canvas.seed_points, [(30, 20)])
    bar1_px = int(editor.canvas.pending_mask.sum())
    self.assertGreater(bar1_px, 0)

    # Shift+click bar 2 -> adds second seed/color to same live preview
    editor._on_color_click_requested(45, 60, True)
    self.assertEqual(editor.canvas.seed_points, [(30, 20), (45, 60)])
    both_px = int(editor.canvas.pending_mask.sum())
    self.assertGreater(both_px, bar1_px)

    # Live slider change (dilation) updates pending mask immediately
    editor.dilationSlider.setValue(0)
    no_dilate_px = int(editor.canvas.pending_mask.sum())
    self.assertLess(no_dilate_px, both_px)

    # Right-click pops only the last seed (bar 2) and keeps bar 1 preview live
    editor._on_color_pop_requested()
    self.assertTrue(editor.canvas.has_pending())
    self.assertEqual(editor.canvas.seed_points, [(30, 20)])
    self.assertEqual(int(editor.canvas.pending_mask.sum()), 12 * 50)

    # Normal click on bar 2 auto-commits bar 1 into mask and previews bar 2
    editor._on_color_click_requested(45, 60, False)
    self.assertEqual(int(editor.canvas.mask.sum()), 12 * 50)
    self.assertTrue(editor.canvas.has_pending())
    self.assertEqual(editor.canvas.seed_points, [(45, 60)])
    self.assertEqual(int(editor.canvas.pending_mask.sum()), 12 * 50)

    # Right-click with 1 remaining seed cancels pending preview cleanly
    editor._on_color_pop_requested()
    self.assertFalse(editor.canvas.has_pending())
    self.assertEqual(editor.canvas.seed_points, [])
    self.assertEqual(int(editor.canvas.mask.sum()), 12 * 50)

    editor.close()

  def test_color_detect_rect_mode_order_free_and_mosaic_switch(self):
    editor = MaskEditorWindow(
      {"is_mosaic": False, "model_name": "pepsi", "use_tta": True, "variations": 1}
    )
    arr = np.full((90, 100, 3), (235, 200, 185), dtype=np.uint8)
    arr[15:25, 15:80] = (100, 190, 215)
    arr[55:65, 15:80] = (100, 190, 215)
    editor._set_loaded_image(
      Image.fromarray(arr, mode="RGB"), "rect_bars", source_path=None
    )

    editor._select_tool(TOOL_COLOR_DETECT)
    editor.dilationSlider.setValue(0)
    editor.colorScopeRectRadio.setChecked(True)
    self.assertFalse(editor.colorEdgeSlider.isEnabled())

    # Order A: drag rect first before sampling any color -> pending rect with 0 px
    editor._on_color_rect_requested((10, 10, 90, 75))
    self.assertTrue(editor.canvas.has_pending())
    self.assertTrue(editor.canvas.pending_show_box)
    self.assertEqual(int(editor.canvas.pending_mask.sum()), 0)

    # Then click a bar -> samples color and live-detects BOTH matching bars inside rect
    editor._on_color_click_requested(30, 20, False)
    self.assertEqual(int(editor.canvas.pending_mask.sum()), 2 * 10 * 65)

    # Commit and verify carryover from connected mode into rect mode
    editor._commit_pending()
    self.assertEqual(int(editor.canvas.mask.sum()), 2 * 10 * 65)
    editor._clear_mask()

    editor.colorScopeConnectedRadio.setChecked(True)
    editor._on_color_click_requested(30, 20, False)
    # Switching to rect mode keeps sampled palette
    editor.colorScopeRectRadio.setChecked(True)
    self.assertFalse(editor.canvas.has_pending())
    self.assertEqual(len(editor._color_seeds), 1)
    editor._on_color_rect_requested((10, 10, 90, 75))
    self.assertEqual(int(editor.canvas.pending_mask.sum()), 2 * 10 * 65)

    # Switching to Mosaic mode auto-switches away from TOOL_COLOR_DETECT to Rect Fill
    editor.mosaicRadio.setChecked(True)
    self.assertEqual(editor.canvas.tool, TOOL_RECT_FILL)

    editor.close()


if __name__ == "__main__":
  unittest.main()
