"""Shared Qt widget for Anima auxiliary prompt and collapsible advanced settings."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
  QCheckBox,
  QComboBox,
  QDoubleSpinBox,
  QGridLayout,
  QGroupBox,
  QHBoxLayout,
  QLabel,
  QLineEdit,
  QSizePolicy,
  QSpinBox,
  QToolButton,
  QVBoxLayout,
  QWidget,
)

from i18n import t
from model import (
  ANIMA_DEFAULT_CACHE_PROMPT,
  ANIMA_DEFAULT_CFG,
  ANIMA_DEFAULT_CFG_SKIP_TAIL,
  ANIMA_DEFAULT_LLLITE_STRENGTH,
  ANIMA_DEFAULT_MAX_SIZE,
  ANIMA_DEFAULT_MOSAIC_BLUR,
  ANIMA_DEFAULT_MOSAIC_DENOISE,
  ANIMA_DEFAULT_NEGATIVE_PROMPT,
  ANIMA_DEFAULT_SEED,
  ANIMA_DEFAULT_STEPS,
  ANIMA_MAX_CFG_SKIP_TAIL,
  ANIMA_MAX_MOSAIC_BLUR,
  ANIMA_MAX_MOSAIC_DENOISE,
  ANIMA_MIN_MOSAIC_DENOISE,
  AnimaSettings,
  anima_default_fp8_storage,
  list_anima_files,
)

MAX_SIZE_OPTIONS = ("512", "768", "1024", "1280", "1536")


class AnimaSettingsPanel(QGroupBox):
  """Anima prompt inputs + collapsible advanced settings panel."""

  settings_changed = Signal()

  def __init__(self, *, compact: bool = False, parent=None):
    super().__init__(parent)
    self._compact = compact
    self._is_mosaic = False
    self._syncing = False
    self._build_ui()
    self.refresh_file_lists()
    self.retranslate_ui()

  def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setSpacing(6)
    if self._compact:
      root.setContentsMargins(6, 8, 6, 6)

    prompt_grid = QGridLayout()
    prompt_grid.setSpacing(4)

    self.positivePromptLabel = QLabel()
    self.positivePromptEdit = QLineEdit()
    self.positivePromptEdit.textChanged.connect(self._emit_changed)

    self.negativePromptLabel = QLabel()
    self.negativePromptEdit = QLineEdit(ANIMA_DEFAULT_NEGATIVE_PROMPT)
    self.negativePromptEdit.textChanged.connect(self._emit_changed)

    self.mosaicDenoiseLabel = QLabel()
    self.mosaicDenoiseSpin = QDoubleSpinBox()
    self.mosaicDenoiseSpin.setRange(ANIMA_MIN_MOSAIC_DENOISE, ANIMA_MAX_MOSAIC_DENOISE)
    self.mosaicDenoiseSpin.setSingleStep(0.05)
    self.mosaicDenoiseSpin.setDecimals(2)
    self.mosaicDenoiseSpin.setValue(ANIMA_DEFAULT_MOSAIC_DENOISE)
    self.mosaicDenoiseSpin.valueChanged.connect(self._emit_changed)

    if self._compact:
      prompt_grid.addWidget(self.positivePromptLabel, 0, 0)
      prompt_grid.addWidget(self.positivePromptEdit, 1, 0)
      prompt_grid.addWidget(self.negativePromptLabel, 2, 0)
      prompt_grid.addWidget(self.negativePromptEdit, 3, 0)
      self.mosaicDenoiseRow = QWidget()
      denoise_layout = QHBoxLayout(self.mosaicDenoiseRow)
      denoise_layout.setContentsMargins(0, 0, 0, 0)
      denoise_layout.setSpacing(6)
      denoise_layout.addWidget(self.mosaicDenoiseLabel)
      denoise_layout.addWidget(self.mosaicDenoiseSpin, 1)
      prompt_grid.addWidget(self.mosaicDenoiseRow, 4, 0)
    else:
      prompt_grid.addWidget(self.positivePromptLabel, 0, 0)
      prompt_grid.addWidget(self.positivePromptEdit, 0, 1)
      prompt_grid.addWidget(self.negativePromptLabel, 1, 0)
      prompt_grid.addWidget(self.negativePromptEdit, 1, 1)
      self.mosaicDenoiseRow = QWidget()
      denoise_layout = QHBoxLayout(self.mosaicDenoiseRow)
      denoise_layout.setContentsMargins(0, 0, 0, 0)
      denoise_layout.setSpacing(6)
      denoise_layout.addWidget(self.mosaicDenoiseSpin)
      denoise_layout.addStretch(1)
      prompt_grid.addWidget(self.mosaicDenoiseLabel, 2, 0)
      prompt_grid.addWidget(self.mosaicDenoiseRow, 2, 1)

    root.addLayout(prompt_grid)

    # Collapsible advanced section
    self.advancedToggle = QToolButton()
    self.advancedToggle.setCheckable(True)
    self.advancedToggle.setChecked(False)
    self.advancedToggle.setArrowType(Qt.ArrowType.RightArrow)
    self.advancedToggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    self.advancedToggle.setAutoRaise(True)
    self.advancedToggle.toggled.connect(self._on_advanced_toggled)
    root.addWidget(self.advancedToggle)

    self.advancedContainer = QWidget()
    self.advancedContainer.setVisible(False)
    adv_grid = QGridLayout(self.advancedContainer)
    adv_grid.setContentsMargins(0, 2, 0, 0)
    adv_grid.setSpacing(4)

    self.stepsLabel = QLabel()
    self.stepsSpin = QSpinBox()
    self.stepsSpin.setRange(1, 100)
    self.stepsSpin.setValue(ANIMA_DEFAULT_STEPS)
    self.stepsSpin.valueChanged.connect(self._emit_changed)

    self.cfgLabel = QLabel()
    self.cfgSpin = QDoubleSpinBox()
    self.cfgSpin.setRange(1.0, 20.0)
    self.cfgSpin.setSingleStep(0.5)
    self.cfgSpin.setDecimals(1)
    self.cfgSpin.setValue(ANIMA_DEFAULT_CFG)
    self.cfgSpin.valueChanged.connect(self._emit_changed)

    self.strengthLabel = QLabel()
    self.strengthSpin = QDoubleSpinBox()
    self.strengthSpin.setRange(0.0, 2.0)
    self.strengthSpin.setSingleStep(0.05)
    self.strengthSpin.setDecimals(2)
    self.strengthSpin.setValue(ANIMA_DEFAULT_LLLITE_STRENGTH)
    self.strengthSpin.valueChanged.connect(self._emit_changed)

    self.seedLabel = QLabel()
    self.seedSpin = QSpinBox()
    self.seedSpin.setRange(-1, 2147483647)
    self.seedSpin.setValue(ANIMA_DEFAULT_SEED)
    self.seedSpin.valueChanged.connect(self._emit_changed)

    self.maxSizeLabel = QLabel()
    self.maxSizeCombo = QComboBox()
    self.maxSizeCombo.addItems(MAX_SIZE_OPTIONS)
    self.maxSizeCombo.setCurrentText(str(ANIMA_DEFAULT_MAX_SIZE))
    self.maxSizeCombo.currentIndexChanged.connect(self._emit_changed)

    self.cfgSkipTailLabel = QLabel()
    self.cfgSkipTailSpin = QSpinBox()
    self.cfgSkipTailSpin.setRange(0, round(ANIMA_MAX_CFG_SKIP_TAIL * 100))
    self.cfgSkipTailSpin.setSingleStep(1)
    self.cfgSkipTailSpin.setSuffix("%")
    self.cfgSkipTailSpin.setValue(round(ANIMA_DEFAULT_CFG_SKIP_TAIL * 100))
    self.cfgSkipTailSpin.valueChanged.connect(self._emit_changed)

    self.fp8Checkbox = QCheckBox()
    self.fp8Checkbox.setChecked(anima_default_fp8_storage())
    self.fp8Checkbox.toggled.connect(self._emit_changed)

    self.cachePromptCheckbox = QCheckBox()
    self.cachePromptCheckbox.setChecked(ANIMA_DEFAULT_CACHE_PROMPT)
    self.cachePromptCheckbox.toggled.connect(self._emit_changed)

    self.diffusionLabel = QLabel()
    self.diffusionCombo = QComboBox()
    self._configure_file_combo(self.diffusionCombo)
    self.diffusionCombo.currentIndexChanged.connect(self._on_file_combo_changed)

    self.controlnetLabel = QLabel()
    self.controlnetCombo = QComboBox()
    self._configure_file_combo(self.controlnetCombo)
    self.controlnetCombo.currentIndexChanged.connect(self._on_file_combo_changed)

    self.mosaicBlurLabel = QLabel()
    self.mosaicBlurSpin = QDoubleSpinBox()
    self.mosaicBlurSpin.setRange(0.0, ANIMA_MAX_MOSAIC_BLUR)
    self.mosaicBlurSpin.setSingleStep(0.5)
    self.mosaicBlurSpin.setDecimals(1)
    self.mosaicBlurSpin.setSuffix(" px")
    self.mosaicBlurSpin.setValue(ANIMA_DEFAULT_MOSAIC_BLUR)
    self.mosaicBlurSpin.valueChanged.connect(self._emit_changed)

    if self._compact:
      rows = [
        (self.stepsLabel, self.stepsSpin),
        (self.cfgLabel, self.cfgSpin),
        (self.cfgSkipTailLabel, self.cfgSkipTailSpin),
        (self.strengthLabel, self.strengthSpin),
        (self.mosaicBlurLabel, self.mosaicBlurSpin),
        (self.seedLabel, self.seedSpin),
        (self.maxSizeLabel, self.maxSizeCombo),
        (self.diffusionLabel, self.diffusionCombo),
        (self.controlnetLabel, self.controlnetCombo),
      ]
      for r, (label, widget) in enumerate(rows):
        adv_grid.addWidget(label, r, 0)
        adv_grid.addWidget(widget, r, 1)
      adv_grid.setColumnStretch(0, 0)
      adv_grid.setColumnStretch(1, 1)
      adv_grid.addWidget(self.fp8Checkbox, len(rows), 0, 1, 2)
      adv_grid.addWidget(self.cachePromptCheckbox, len(rows) + 1, 0, 1, 2)
    else:
      adv_grid.addWidget(self.stepsLabel, 0, 0)
      adv_grid.addWidget(self.stepsSpin, 0, 1)
      adv_grid.addWidget(self.cfgLabel, 0, 2)
      adv_grid.addWidget(self.cfgSpin, 0, 3)
      adv_grid.addWidget(self.strengthLabel, 0, 4)
      adv_grid.addWidget(self.strengthSpin, 0, 5)

      adv_grid.addWidget(self.seedLabel, 1, 0)
      adv_grid.addWidget(self.seedSpin, 1, 1)
      adv_grid.addWidget(self.maxSizeLabel, 1, 2)
      adv_grid.addWidget(self.maxSizeCombo, 1, 3)
      adv_grid.addWidget(self.cfgSkipTailLabel, 1, 4)
      adv_grid.addWidget(self.cfgSkipTailSpin, 1, 5)

      adv_grid.addWidget(self.fp8Checkbox, 2, 0, 1, 3)
      adv_grid.addWidget(self.cachePromptCheckbox, 2, 3, 1, 3)

      adv_grid.addWidget(self.diffusionLabel, 3, 0)
      adv_grid.addWidget(self.diffusionCombo, 3, 1, 1, 2)
      adv_grid.addWidget(self.controlnetLabel, 3, 3)
      adv_grid.addWidget(self.controlnetCombo, 3, 4, 1, 2)

      adv_grid.addWidget(self.mosaicBlurLabel, 4, 0)
      adv_grid.addWidget(self.mosaicBlurSpin, 4, 1)

    root.addWidget(self.advancedContainer)
    self.set_mosaic_mode(False)

  def retranslate_ui(self) -> None:
    self.setTitle(t("anima.settings_group"))
    self.positivePromptLabel.setText(
      t("anima.prompt_label_compact" if self._compact else "anima.prompt_label")
    )
    self.positivePromptEdit.setPlaceholderText(t("anima.prompt_placeholder"))
    self.positivePromptEdit.setToolTip(t("anima.prompt_tooltip"))

    self.negativePromptLabel.setText(
      t(
        "anima.negative_prompt_label_compact"
        if self._compact
        else "anima.negative_prompt_label"
      )
    )
    self.negativePromptEdit.setPlaceholderText(t("anima.negative_prompt_placeholder"))
    self.negativePromptEdit.setToolTip(t("anima.negative_prompt_tooltip"))

    self.mosaicDenoiseLabel.setText(
      t(
        "anima.mosaic_denoise_label_compact"
        if self._compact
        else "anima.mosaic_denoise_label"
      )
    )
    self.mosaicDenoiseSpin.setToolTip(t("anima.mosaic_denoise_tooltip"))

    self.advancedToggle.setText(t("anima.advanced_toggle"))
    self.stepsLabel.setText(t("anima.steps_label"))
    self.cfgLabel.setText(t("anima.cfg_label"))
    self.strengthLabel.setText(
      t("anima.lllite_label_compact" if self._compact else "anima.lllite_label")
    )
    self.mosaicBlurLabel.setText(
      t(
        "anima.mosaic_blur_label_compact"
        if self._compact
        else "anima.mosaic_blur_label"
      )
    )
    self.mosaicBlurSpin.setSpecialValueText(t("anima.mosaic_blur_auto"))
    self.mosaicBlurSpin.setToolTip(t("anima.mosaic_blur_tooltip"))
    self.seedLabel.setText(t("anima.seed_label"))
    self.seedSpin.setSpecialValueText(t("anima.seed_random"))
    self.maxSizeLabel.setText(t("anima.max_size_label"))
    self.cfgSkipTailLabel.setText(t("anima.tail_cfg_label"))
    self.cfgSkipTailSpin.setToolTip(t("anima.tail_cfg_tooltip"))

    self.fp8Checkbox.setText(t("anima.fp8_checkbox"))
    self.fp8Checkbox.setToolTip(t("anima.fp8_tooltip"))
    self.cachePromptCheckbox.setText(t("anima.cache_prompt_checkbox"))
    self.cachePromptCheckbox.setToolTip(t("anima.cache_prompt_tooltip"))

    self.diffusionLabel.setText(t("anima.diffusion_label"))
    self.controlnetLabel.setText(t("anima.controlnet_label"))

    for combo in (self.diffusionCombo, self.controlnetCombo):
      if combo.count() == 1 and combo.itemData(0) == "":
        combo.setItemText(0, t("anima.none_found"))
    self._update_file_combo_tooltips()

  @staticmethod
  def _configure_file_combo(combo: QComboBox) -> None:
    combo.setSizeAdjustPolicy(
      QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    combo.setMinimumContentsLength(1)
    combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    combo.view().setTextElideMode(Qt.TextElideMode.ElideNone)

  def _update_file_combo_tooltips(self) -> None:
    for combo, key in (
      (self.diffusionCombo, "anima.diffusion_tooltip"),
      (self.controlnetCombo, "anima.controlnet_tooltip"),
    ):
      base = t(key)
      selected = combo.currentData() or ""
      combo.setToolTip(f"{base}\n{selected}" if selected else base)

  def _on_file_combo_changed(self, *_args) -> None:
    self._update_file_combo_tooltips()
    self._emit_changed()

  def _on_advanced_toggled(self, expanded: bool) -> None:
    self.advancedToggle.setArrowType(
      Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
    )
    self.advancedContainer.setVisible(expanded)

  def _emit_changed(self, *_args) -> None:
    if not self._syncing:
      self.settings_changed.emit()

  def refresh_file_lists(self) -> None:
    self._syncing = True
    try:
      self._populate_combo(self.diffusionCombo, list_anima_files("diffusion"))
      self._populate_combo(self.controlnetCombo, list_anima_files("controlnet"))
      self._update_file_combo_tooltips()
    finally:
      self._syncing = False

  @staticmethod
  def _populate_combo(combo: QComboBox, files: list) -> None:
    prev = combo.currentData() or ""
    combo.clear()
    if not files:
      combo.addItem(t("anima.none_found"), "")
      combo.setEnabled(False)
      combo.view().setMinimumWidth(0)
      return
    metrics = combo.fontMetrics()
    max_text_width = 0
    for idx, path in enumerate(files):
      combo.addItem(path.name, path.name)
      combo.setItemData(idx, path.name, Qt.ItemDataRole.ToolTipRole)
      max_text_width = max(max_text_width, metrics.horizontalAdvance(path.name))
    combo.view().setMinimumWidth(max_text_width + 32)
    combo.setEnabled(len(files) > 1)
    if prev:
      idx = combo.findData(prev)
      if idx >= 0:
        combo.setCurrentIndex(idx)

  def set_mosaic_mode(self, is_mosaic: bool) -> None:
    self._is_mosaic = bool(is_mosaic)
    self.mosaicDenoiseRow.setVisible(self._is_mosaic)
    if not self._compact:
      self.mosaicDenoiseLabel.setVisible(self._is_mosaic)
    self.mosaicBlurLabel.setVisible(self._is_mosaic)
    self.mosaicBlurSpin.setVisible(self._is_mosaic)

  def get_settings(self) -> dict:
    diff_file = self.diffusionCombo.currentData() or ""
    ctrl_file = self.controlnetCombo.currentData() or ""
    return AnimaSettings(
      positive_prompt=self.positivePromptEdit.text(),
      negative_prompt=self.negativePromptEdit.text(),
      steps=self.stepsSpin.value(),
      cfg_scale=self.cfgSpin.value(),
      lllite_strength=self.strengthSpin.value(),
      seed=self.seedSpin.value(),
      max_size=int(self.maxSizeCombo.currentText()),
      use_fp8_storage=self.fp8Checkbox.isChecked(),
      cache_prompt_embeds=self.cachePromptCheckbox.isChecked(),
      cfg_skip_tail=self.cfgSkipTailSpin.value() / 100.0,
      mosaic_denoise=self.mosaicDenoiseSpin.value(),
      mosaic_blur=self.mosaicBlurSpin.value(),
      diffusion_file=diff_file,
      controlnet_file=ctrl_file,
    ).to_dict()

  def set_settings(self, data: dict | None) -> None:
    settings = AnimaSettings.from_dict(data)
    self._syncing = True
    try:
      if self.positivePromptEdit.text() != settings.positive_prompt:
        self.positivePromptEdit.setText(settings.positive_prompt)
      if self.negativePromptEdit.text() != settings.negative_prompt:
        self.negativePromptEdit.setText(settings.negative_prompt)
      self.stepsSpin.setValue(settings.steps)
      self.cfgSpin.setValue(settings.cfg_scale)
      self.strengthSpin.setValue(settings.lllite_strength)
      self.seedSpin.setValue(settings.seed)
      self.fp8Checkbox.setChecked(bool(settings.use_fp8_storage))
      self.cachePromptCheckbox.setChecked(bool(settings.cache_prompt_embeds))
      self.cfgSkipTailSpin.setValue(round(settings.cfg_skip_tail * 100))
      self.mosaicDenoiseSpin.setValue(settings.mosaic_denoise)
      self.mosaicBlurSpin.setValue(settings.mosaic_blur)
      idx = self.maxSizeCombo.findText(str(settings.max_size))
      if idx >= 0:
        self.maxSizeCombo.setCurrentIndex(idx)
      if settings.diffusion_file:
        d_idx = self.diffusionCombo.findData(settings.diffusion_file)
        if d_idx >= 0:
          self.diffusionCombo.setCurrentIndex(d_idx)
      if settings.controlnet_file:
        c_idx = self.controlnetCombo.findData(settings.controlnet_file)
        if c_idx >= 0:
          self.controlnetCombo.setCurrentIndex(c_idx)
    finally:
      self._syncing = False
