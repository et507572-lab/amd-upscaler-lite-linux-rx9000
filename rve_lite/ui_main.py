"""RVE-Lite main window (PySide6) — RVE-style layout."""
import json
import os
import re
import subprocess
import sys
import threading

from PySide6.QtCore import QThread, Qt, Signal, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QSpinBox, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from . import __version__
from . import caches
from . import models_registry as mr
from . import pipeline
from .settings import Settings

if getattr(sys, "frozen", False):
    APP_DIR = os.path.dirname(sys.executable)
else:
    APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_PATH = os.path.join(APP_DIR, "settings.json")

VIDEO_ENCODERS = ["libx265", "av1_amf", "hevc_amf"]  # x265 = stable default; AMF can hang the driver
PRESETS = ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium",
           "slow", "slower", "veryslow"]
PIX_FMTS = ["yuv420p10le", "p010le", "yuv420p"]
CONTAINERS = ["mkv", "mp4"]
AUDIO_ENCODERS = ["copy_audio", "aac", "libopus", "flac"]
AUDIO_BITRATES = ["96k", "128k", "192k", "320k"]
SUB_ENCODERS = ["copy_subtitle", "ass", "srt", "webvtt"]
SEGMENT_MINUTES = [0, 5, 10, 20, 30]


def _seg_seconds(txt):
    """'0（不分段）' -> 0;  '10 分鐘' -> 600"""
    return 0 if txt.startswith("0") else int(txt.split()[0]) * 60


def _seg_plan(man, cfg):
    """(frames per segment, segment count) for the global progress bar.

    segment_seconds=0 means "no segmentation": the whole file is one segment,
    so the frame count must come from the source duration, not a 600 s guess.
    """
    info = man.get("info") or {}
    seg_sec = float(man.get("segment_seconds") or 0)
    if seg_sec <= 0:
        seg_sec = float(info.get("duration") or 0) or 600.0
    f = pipeline.norm_factor(cfg) if pipeline.stage_model(cfg, "interpolate") else 1.0
    frames = max(1, int(round(seg_sec * float(info.get("fps") or 24) * f)))
    return frames, max(1, len(man.get("segments") or [1]))


def _info_rows(info, cfg):
    interp_on = bool(pipeline.stage_model(cfg, "interpolate"))
    f = pipeline.norm_factor(cfg) if interp_on else 1.0
    res = pipeline.effective_scale(cfg)
    enc = cfg.get("encoder", {})
    w, h = info.get("width") or 0, info.get("height") or 0
    tw, th = pipeline.target_size(w, h, res) if w and h else (0, 0)
    fps = info.get("fps") or 0.0
    frames_in = int(round((info.get("duration") or 0) * fps))
    bits_in = 10 if "10" in (info.get("pix_fmt") or "") else 8
    _pf = str(enc.get("pix_fmt", ""))
    bits_out = 10 if (_pf.endswith("10le") or _pf.startswith("p010")) else 8
    ext = os.path.splitext(info.get("path", ""))[1].lstrip(".") or "?"
    n = max(1, int(f))
    return [
        ("FPS", f"{fps:.1f} -> {fps * f:.1f}"
         + ("（唔插幀：Interpolate 未開）" if not interp_on else "")),
        ("Resolution", f"{w}x{h} -> {tw}x{th}"
         + ("（唔放大：upscale 未開）" if (tw == w and th == h) else "")),
        ("Frame Count", f"{frames_in} -> {int(round(frames_in * n))}"),
        ("Encoder", f"{info.get('vcodec', '?')} -> {enc.get('video', 'libx265')}"),
        ("Container", f"{ext} -> {enc.get('container', 'mkv')}"),
        ("Color Space", "same -> same"),
        ("Pixel Format", f"{info.get('pix_fmt', '?')} -> {enc.get('pix_fmt', 'yuv420p10le')}"),
        ("HDR", "False -> False"),
        ("Bit Depth", f"{bits_in} bit -> {bits_out} bit"),
    ]


class PipelineWorker(QThread):
    log = Signal(str)
    # ETA slot is object: native engine emits elapsed seconds (float), backend emits a str
    progress = Signal(int, int, object, int, int, str)
    plan = Signal(int, int)          # (frames per segment, segment count) for the current job
    finished_job = Signal(str, str)
    failed = Signal(str, str)
    dedup_rate = Signal(str)
    job_started = Signal(str)     # job_dir: lets the UI sample live preview frames

    def __init__(self, jobs, stop_flag):
        super().__init__()
        self.jobs = jobs
        self.stop_flag = stop_flag

    @staticmethod
    def _fallback_job_dir(item):
        """Best-effort job id for the error path when prepare() itself failed."""
        man = item[0] if isinstance(item, tuple) and len(item) == 2 else item
        if isinstance(man, dict):
            return str(man.get("job_dir", ""))
        return str(man or "")

    def run(self):
        for item in self.jobs:
            if self.stop_flag.is_set():
                break
            jd = self._fallback_job_dir(item)
            try:
                # folder mode queues plain paths and prepares lazily, so picking a
                # 24-episode folder does not split/encode all of them up front.
                if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                    path, cfg = item
                    self.log.emit(f"[prepare] {os.path.basename(path)}")
                    man = pipeline.prepare(path, cfg)
                else:
                    man, cfg = item
                jd = man.get("job_dir", jd)
                self.job_started.emit(jd)
                self.plan.emit(*_seg_plan(man, cfg))
                out = pipeline.run(man, cfg,
                                   on_log=lambda s: self.log.emit(s),
                                   on_progress=lambda fps, fr, e, i, t, st:
                                       self.progress.emit(fps, fr, e, i, t, st),
                                   stop_flag=self.stop_flag)
                self.dedup_rate.emit(f"{man.get('dedup_rate', 0.0):.1f}")
                self.finished_job.emit(man["job_dir"], "done:" + out)
            except pipeline.StopRequested:
                self.log.emit("[stop] 已停止，進度已保存（可續）")
                self.finished_job.emit(jd, "paused")
                break
            except Exception as e:  # noqa: BLE001
                self.log.emit(f"[error] {e}")
                self.failed.emit(jd, str(e))


class MainWindow(QMainWindow):
    probe_done = Signal()          # probe thread → GUI thread (queued connection)
    preview_frame = Signal(object) # jpeg bytes from the preview grabber thread

    def __init__(self, selftest=False):
        super().__init__()
        self.selftest = selftest
        self.settings = Settings(SETTINGS_PATH)
        self.current_input = ""
        self.queue_manifests = []
        self.worker = None
        self.stop_flag = threading.Event()
        self.player = None
        self._loading = True
        self.setWindowTitle(f"RVE-Lite v{__version__}")
        self.resize(1280, 800)
        self._probe_cache = {}       # path -> info (probe once per file)
        self._job_plan = None        # (seg_frames, total_segments) for global progress
        self._preview_job_dir = None
        self._preview_out_fps = 0.0
        self._preview_pos = (0, 0)   # (idx, frame) from the last on_progress
        self._preview_busy = False
        self._seg_done = 0
        self._seg_t0 = None
        self._build()
        self.probe_done.connect(self._refresh_info)
        self.preview_frame.connect(self._show_preview_frame)
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(2000)
        self._preview_timer.timeout.connect(self._grab_preview)
        self._apply_timer = QTimer(self)
        self._apply_timer.setSingleShot(True)
        self._apply_timer.setInterval(300)
        self._apply_timer.timeout.connect(self._apply_settings)
        self._load_settings()
        self._loading = False
        # no _on_settings_changed() here: opening the app must not rewrite
        # settings.json (legacy values the combos cannot show would be lost).
        self._refresh_info()
        if not selftest:
            QTimer.singleShot(400, self._offer_resume)

    def closeEvent(self, event):
        w = self.worker
        if w is not None and hasattr(w, "isRunning") and w.isRunning():
            ans = QMessageBox.question(
                self, "RVE-Lite",
                "而家仲喺度 render。\n\n要停咗佢再關窗嗎？\n"
                "（進度已經保存，下次開 app 可以續跑）",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)   # 預設 = 唔關
            if ans != QMessageBox.Yes:
                event.ignore()
                return
            self.stop_flag.set()
            self.lbl_status.setText("Status: Stopping…（等本幀完成）")
            self.log("[close] 使用者確認：停止 render 後關窗")
            wait = getattr(w, "wait", None)      # fake workers in tests have none
            if callable(wait):
                for _ in range(300):          # up to 30 s, keep the window responsive
                    if wait(100):
                        break
                    QApplication.processEvents()
                else:
                    self.log("[close] 等 30 秒仍未停，強制結束 worker")
                    term = getattr(w, "terminate", None)
                    if callable(term):
                        term()
                        wait(2000)
        # flush a pending 300 ms debounced settings save before the window dies
        if self._apply_timer.isActive():
            self._apply_timer.stop()
            self._apply_settings()
        super().closeEvent(event)

    # ---------- build ----------
    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        top = QHBoxLayout()
        outer.addLayout(top, 1)

        side = QFrame()
        side.setFixedWidth(150)
        sv = QVBoxLayout(side)
        for txt in ("Home", "Settings", "Download"):
            b = QPushButton(txt)
            b.setEnabled(txt == "Home")
            sv.addWidget(b)
        sv.addStretch(1)
        top.addWidget(side)

        self.tabs = QTabWidget()
        top.addWidget(self.tabs, 3)

        right = QWidget()
        rv = QVBoxLayout(right)
        self.preview_btn = QCheckBox("完成後播放預覽")
        rv.addWidget(self.preview_btn)
        self.preview_label = QLabel("預覽")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setFrameShape(QFrame.StyledPanel)
        self.preview_label.setMinimumSize(360, 240)
        rv.addWidget(self.preview_label)
        rv.addStretch(1)
        top.addWidget(right, 2)

        self._tab_general()
        self._tab_encoder()
        self._tab_queue()
        self._tab_advanced()
        self._tab_logs()

        bottom = QHBoxLayout()
        self.btn_start = QPushButton("▶ Start")
        self.btn_stop = QPushButton("✖ Stop")
        self.progress = QProgressBar()
        self.lbl_status = QLabel("Status: Idle")
        self.lbl_fps = QLabel("FPS: ")
        self.lbl_eta = QLabel("ETA: ")
        self.lbl_dedup = QLabel("Dedup 命中率: —")
        for wdg in (self.btn_start, self.btn_stop):
            bottom.addWidget(wdg)
        bottom.addWidget(self.progress, 1)
        for wdg in (self.lbl_status, self.lbl_fps, self.lbl_eta, self.lbl_dedup):
            bottom.addWidget(wdg)
        outer.addLayout(bottom)
        self.btn_start.clicked.connect(self.start_render)
        self.btn_stop.clicked.connect(self.stop_render)
        self.preview_btn.toggled.connect(self._on_settings_changed)

    def _stage_row(self, parent, key, title, kinds, extra=None):
        row = QHBoxLayout()
        chk = QCheckBox(title)
        combo = QComboBox()
        combo.setMinimumWidth(340)
        for e in mr.list_models(kinds):
            combo.addItem(e["label"], e["name"])
        row.addWidget(chk)
        row.addWidget(combo, 1)
        if extra is not None:
            row.addWidget(extra)
        parent.addLayout(row)
        setattr(self, f"chk_{key}", chk)
        setattr(self, f"cmb_{key}", combo)
        widgets = [chk, combo] + ([extra] if extra is not None else [])
        if not hasattr(self, "_stage_rows"):
            self._stage_rows = {}
        self._stage_rows[key] = widgets

    def _tab_general(self):
        w = QWidget()
        v = QVBoxLayout(w)
        row = QHBoxLayout()
        self.ed_input = QLineEdit()
        self.ed_input.setReadOnly(True)
        b = QPushButton("Select Input File")
        b.clicked.connect(self.pick_input)
        row.addWidget(self.ed_input, 1)
        row.addWidget(b)
        v.addLayout(row)
        self.ed_output_dir = QLineEdit()
        self.ed_output_dir.setReadOnly(True)
        v.addWidget(self.ed_output_dir)
        v.addWidget(QLabel("Backend: pytorch (rocm)"))

        self.factor_spin = QDoubleSpinBox()
        self.factor_spin.setRange(1.0, 4.0)
        self.factor_spin.setSingleStep(1.0)   # integer factors only (RIFE)
        self.factor_spin.setDecimals(0)
        self.factor_spin.setValue(2.0)
        self._stage_row(v, "interpolate", "Interpolate", "interpolate", self.factor_spin)
        self._stage_row(v, "decompress", "Decompress", "decompress")
        self._stage_row(v, "denoise", "Denoise", "denoise")
        self._stage_row(v, "upscale", "Upscale", "upscale")

        resrow = QHBoxLayout()
        resrow.addWidget(QLabel("Resolution multiplier"))
        self.res_spin = QDoubleSpinBox()
        self.res_spin.setRange(1.0, 2.0)
        self.res_spin.setSingleStep(0.1)
        self.res_spin.setDecimals(1)
        self.res_spin.setValue(2.0)
        resrow.addWidget(self.res_spin)
        resrow.addStretch(1)
        v.addLayout(resrow)

        segrow = QHBoxLayout()
        segrow.addWidget(QLabel("Segment length（開銷實測 0.28s/段，只影響斷點粒度）"))
        self.cmb_segment = QComboBox()
        self.cmb_segment.addItems([("0（不分段）" if m == 0 else f"{m} 分鐘")
                                   for m in SEGMENT_MINUTES])
        segrow.addWidget(self.cmb_segment)
        segrow.addStretch(1)
        v.addLayout(segrow)

        self.chk_single = QCheckBox(
            "單段模式（插幀＋放大一次過；只限 ≤2 個 model，較快、無 passA 中間檔）")
        v.addWidget(self.chk_single)

        add = QPushButton("+ Add to Render Queue（單檔）")
        add.clicked.connect(self.add_to_queue)
        v.addWidget(add)

        mode_row = QHBoxLayout()
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["單檔模式", "資料夾模式（自動排隊）"])
        mode_row.addWidget(self.cmb_mode)
        self.btn_folder = QPushButton("揀資料夾 → 全部加入隊列")
        self.btn_folder.clicked.connect(self.add_folder_to_queue)
        self.btn_folder.setEnabled(False)
        mode_row.addWidget(self.btn_folder)
        mode_row.addStretch(1)
        v.addLayout(mode_row)
        self.cmb_mode.currentIndexChanged.connect(
            lambda i: self.btn_folder.setEnabled(i == 1))

        gb = QGroupBox("Media info")
        g = QGridLayout(gb)
        self.info_labels = {}
        probe_stub = {"width": 0, "height": 0, "fps": 0, "duration": 0,
                      "pix_fmt": "", "vcodec": "", "path": ""}
        for i, (k, _) in enumerate(_info_rows(probe_stub, self.settings.data)):
            lab = QLabel(k + ":")
            val = QLabel("-")
            val.setTextInteractionFlags(Qt.TextSelectableByMouse)
            g.addWidget(lab, i, 0)
            g.addWidget(val, i, 1)
            self.info_labels[k] = val
        v.addWidget(gb)
        v.addStretch(1)
        self.tabs.addTab(w, "General")

        self.factor_spin.valueChanged.connect(self._on_settings_changed)
        self.res_spin.valueChanged.connect(self._on_settings_changed)
        self.chk_single.toggled.connect(self._on_settings_changed)
        self.chk_single.toggled.connect(self._apply_single_mode)
        self.cmb_segment.currentIndexChanged.connect(self._on_settings_changed)
        for k in ("interpolate", "decompress", "denoise", "upscale"):
            getattr(self, f"chk_{k}").toggled.connect(self._on_settings_changed)
            getattr(self, f"cmb_{k}").currentIndexChanged.connect(self._on_settings_changed)
        self.chk_upscale.toggled.connect(self._apply_upscale_state)
        self.chk_interpolate.toggled.connect(self._apply_interp_state)

    def _tab_encoder(self):
        w = QWidget()
        f = QFormLayout(w)
        self.cmb_video = QComboBox(); self.cmb_video.addItems(VIDEO_ENCODERS)
        self.cmb_video.setToolTip(
            "libx265 = 穩定（建議）｜av1_amf = AMD 硬件 AV1（編碼 5.9× 快，但有色彩標籤問題）｜"
            "hevc_amf = AMD 硬件 HEVC，寫檔快 ~9x，"
            "但實測同 ROCm 運算同時跑會令顯示驅動閃退（hipErrorLaunchFailure）\n"
            "AMF 嘅 quality 值會當作 QP（唔同 x265 CRF）：想同 x265 crf16 相若大小，"
            "av1_amf 用 QP≈32、hevc_amf 用 QP≈14")
        self.cmb_speed = QComboBox(); self.cmb_speed.addItems(PRESETS)
        self.spin_quality = QDoubleSpinBox()
        self.spin_quality.setRange(10.0, 40.0); self.spin_quality.setSingleStep(0.1)
        self.spin_quality.setDecimals(1); self.spin_quality.setValue(16.0)
        self.cmb_container = QComboBox(); self.cmb_container.addItems(CONTAINERS)
        self.cmb_pixfmt = QComboBox(); self.cmb_pixfmt.addItems(PIX_FMTS)
        self.cmb_audio = QComboBox(); self.cmb_audio.addItems(AUDIO_ENCODERS)
        self.cmb_abitrate = QComboBox(); self.cmb_abitrate.addItems(AUDIO_BITRATES)
        self.cmb_sub = QComboBox(); self.cmb_sub.addItems(SUB_ENCODERS)
        self.lbl_quality = QLabel("Video Quality (CRF)")
        for label, wd in (("Video Encoder", self.cmb_video), ("Video Encoder Speed", self.cmb_speed),
                          (self.lbl_quality, self.spin_quality), ("Container", self.cmb_container),
                          ("Pixel Format", self.cmb_pixfmt), ("Audio Encoder", self.cmb_audio),
                          ("Audio Bitrate", self.cmb_abitrate), ("Subtitle Encoder", self.cmb_sub)):
            f.addRow(label, wd)
        self.tabs.addTab(w, "Encoder Options")
        for wd in (self.cmb_video, self.cmb_speed, self.cmb_container, self.cmb_pixfmt,
                   self.cmb_audio, self.cmb_abitrate, self.cmb_sub):
            wd.currentIndexChanged.connect(self._on_settings_changed)
        self.spin_quality.valueChanged.connect(self._on_settings_changed)
        self.cmb_video.currentIndexChanged.connect(self._apply_video_encoder_state)
        self.cmb_audio.currentIndexChanged.connect(self._apply_audio_state)

    def _tab_queue(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["檔案", "進度", "階段", "操作"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        v.addWidget(self.table)
        qbtns = QHBoxLayout()
        self.btn_queue_remove = QPushButton("移除選中")
        self.btn_queue_clear = QPushButton("清空隊列")
        self.btn_queue_remove.clicked.connect(self.remove_selected_queue)
        self.btn_queue_clear.clicked.connect(self.clear_queue)
        qbtns.addWidget(self.btn_queue_remove)
        qbtns.addWidget(self.btn_queue_clear)
        qbtns.addStretch(1)
        v.addLayout(qbtns)
        self.tabs.addTab(w, "Render Queue")

    def _tab_advanced(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.chk_tiling = QCheckBox("Tiling (Upscale/Restoration)")
        self.cmb_tile = QComboBox(); self.cmb_tile.addItems(["512", "768", "1024"])
        self.chk_ensemble = QCheckBox("ensemble（預設關：慢 41%，畫質差異平均只有 0.19/255）")
        self.chk_drba = QCheckBox("DRBA 插幀（預設開；RIFE 4.26-full 用，streaming）")
        drba_row = QHBoxLayout()
        drba_row.addWidget(QLabel("DRBA 解像度（flow/DRM；細啲快啲、近似多啲）"))
        self.cmb_drba_div = QComboBox()
        self.cmb_drba_div.addItems(["1", "2", "4"])
        self.cmb_drba_div.setToolTip(
            "DRBA 內部 flow/DRM 解像度：\n"
            "1 = 全解像度（最準，最慢）\n"
            "2 = 1/2 解像度（預設，平衡）\n"
            "4 = 1/4 解像度（最快，近似較多）"
        )
        drba_row.addWidget(self.cmb_drba_div)
        drba_row.addStretch(1)
        self.spin_gpu = QDoubleSpinBox()
        self.spin_gpu.setRange(0, 1); self.spin_gpu.setDecimals(0)
        self.chk_keep = QCheckBox("完成後保留中間檔（Pass A/B）")
        self.chk_safe_cache = QCheckBox("安全調優模式（今次唔讀寫 MIOpen 快取，重開 app 生效）")
        self.chk_alloc = QCheckBox("expandable_segments allocator（實驗：ROCm 未實測，重開 app 生效）")
        self.chk_wino = QCheckBox("Winograd 調優（完整 find，含 Winograd kernel；首次較慢，重開 app 生效）")
        self.chk_migx = QCheckBox("MIGraphX fp16 upscale（v2：NV12 一體化 ctypes，實測快 ~30%；720p+ 用，細幀／失敗自動 fallback torch fp16）")
        self.chk_span = QCheckBox("自訂 SPAN NHWC kernels（預設開；只支援 1280×720＋AnimeJaNai SPAN ONNX，其他解像度／模型自動 fallback MIGX）")
        self.chk_span.setToolTip(
            "自訂 HIP SPAN NHWC upscaler：\n"
            "只支援 1280×720 輸入＋AnimeJaNai Balanced SPAN ONNX（8×64）\n"
            "其他解像度／模型／結構不符 → 自動 fallback MIGX\n"
            "MIGraphX 未開時此選項唔生效"
        )
        self.chk_debug_timing = QCheckBox("Debug timing（log 每階段 ms／wait 明細；會加同步、稍慢）")
        self.chk_debug_timing.setToolTip(
            "開時 engine 額外 log [engine][debug]：各階段 per-frame ms、\n"
            "rife/up 呼叫次數、put／wr_write／enc_wait 等待時間；\n"
            "診斷用，日常渲染可關"
        )
        tune_row = QHBoxLayout()
        tune_row.addWidget(QLabel("MIGraphX 調優（use_migraphx 開先有效；exhaustive 編譯較慢）"))
        self.cmb_migx_tune = QComboBox()
        self.cmb_migx_tune.addItems(["default", "exhaustive", "fusion", "exhaustive+fusion"])
        tune_row.addWidget(self.cmb_migx_tune)
        tune_row.addStretch(1)
        v.addLayout(tune_row)
        aa_row = QHBoxLayout()
        aa_row.addWidget(QLabel("邊緣反鋸齒（APISR 等銳化 model 用；SPANPlus 唔需要）"))
        self.cmb_edge_aa = QComboBox()
        self.cmb_edge_aa.addItems(["關", "0.35", "0.45", "0.60", "0.80"])
        aa_row.addWidget(self.cmb_edge_aa)
        aa_row.addStretch(1)
        v.addLayout(aa_row)
        sharp_row = QHBoxLayout()
        sharp_row.addWidget(QLabel("銳化%（unsharp mask；B3/Compact 預設 100，0 = 關）"))
        self.spin_sharp = QSpinBox()
        self.spin_sharp.setRange(0, 200); self.spin_sharp.setSingleStep(10)
        self.spin_sharp.setValue(100)
        sharp_row.addWidget(self.spin_sharp)
        sharp_row.addStretch(1)
        v.addLayout(sharp_row)
        dedup_row = QHBoxLayout()
        dedup_row.addWidget(QLabel("Dedup MSE（放大階段；0 = 關）"))
        self.spin_dedup_mse = QSpinBox()
        self.spin_dedup_mse.setRange(0, 100); self.spin_dedup_mse.setSingleStep(5)
        self.spin_dedup_mse.setValue(20)
        self.spin_dedup_mse.setToolTip(
            "Dedup MSE 閾值（duplicate 幀偵測）：\n"
            "0 = 關（唔 skip duplicate）\n"
            "5 = 極嚴格（幾乎零 ghosting，可跳少）\n"
            "10 = 安全（diff ~3/255，難見 ghosting）\n"
            "20 = 較寬（可跳多啲，ghosting 風險升）\n"
            "50 = 寬（可跳極多，ghosting 風險高）"
        )
        dedup_row.addWidget(self.spin_dedup_mse)
        dedup_row.addStretch(1)
        v.addLayout(dedup_row)
        dfg_row = QHBoxLayout()
        dfg_row.addWidget(QLabel("Dedup MSE（補幀 RIFE 階段；0 = 唔 dedup 補幀）"))
        self.spin_dedup_mse_rife = QSpinBox()
        self.spin_dedup_mse_rife.setRange(0, 100)
        self.spin_dedup_mse_rife.setSingleStep(1)
        self.spin_dedup_mse_rife.setValue(1)
        self.spin_dedup_mse_rife.setToolTip(
            "補幀（RIFE）階段專用的重複門檻（1/4 luma MSE，同放大門檻分開）：\n"
            "0 = 唔 dedup 補幀\n"
            "1 = 最嚴格（只跳幾乎完全相同）\n"
            "3 = 約同放大門檻一致\n"
            "數值越細越保守")
        dfg_row.addWidget(self.spin_dedup_mse_rife)
        dfg_row.addStretch(1)
        v.addLayout(dfg_row)
        dmode_row = QHBoxLayout()
        dmode_row.addWidget(QLabel("Dedup 模式"))
        self.cmb_dedup_mode = QComboBox()
        self.cmb_dedup_mode.addItems(["關", "只放大", "只補幀", "兩個"])
        self.cmb_dedup_mode.setToolTip(
            "Dedup 模式（duplicate 幀 skip 邊個 stage）：\n"
            "關 = 唔 skip\n"
            "只放大 = RIFE 照跑，放大 skip（copy previous upscaled）—— 預設\n"
            "只補幀 = 放大照跑，RIFE skip（mid = copy previous）\n"
            "兩個 = RIFE ＋ 放大都 skip（最省）"
        )
        dmode_row.addWidget(self.cmb_dedup_mode)
        dmode_row.addStretch(1)
        v.addLayout(dmode_row)

        yld_row = QHBoxLayout()
        yld_row.addWidget(QLabel("讓路 sleep（0 = 最快；加大可令桌面唔卡）"))
        self.cmb_yield = QComboBox()
        self.cmb_yield.addItems(["關 (0 ms)", "1 ms", "2 ms", "4 ms", "8 ms"])
        yld_row.addWidget(self.cmb_yield)
        yld_row.addStretch(1)
        v.addLayout(yld_row)
        self.lbl_cache = QLabel("")
        btn_clear = QPushButton("清除 MIOpen 快取")
        btn_clear.clicked.connect(self.clear_miopen_cache)
        btn_test = QPushButton("10 秒試跑（驗證超頻穩定性）")
        btn_test.clicked.connect(self.quick_test10s)
        btn_resume = QPushButton("手動續跑（揀 job 資料夾）")
        btn_resume.clicked.connect(self.manual_resume)
        btn_reset = QPushButton("還原預設設定")
        btn_reset.setToolTip("將設定還原為程式預設（保留最近工作紀錄 last_jobs）")
        btn_reset.clicked.connect(self.reset_defaults)
        for wd in (self.chk_tiling, self.cmb_tile, self.chk_ensemble, self.spin_gpu,
                   self.chk_keep, self.chk_safe_cache, self.chk_alloc, self.chk_wino,
                   self.chk_migx, self.chk_span, self.chk_debug_timing,
                   self.lbl_cache, btn_clear, btn_test, btn_resume, btn_reset):
            v.addWidget(wd)
        # DRBA row goes right below ensemble
        idx_ens = v.indexOf(self.chk_ensemble)
        v.insertWidget(idx_ens + 1, self.chk_drba)
        v.insertLayout(idx_ens + 2, drba_row)
        self._refresh_cache_label()
        v.addStretch(1)
        self.tabs.addTab(w, "Advanced")
        self._adv_page = w
        self.tabs.currentChanged.connect(self._on_tab_changed)
        for wd in (self.chk_tiling, self.chk_ensemble, self.chk_drba, self.chk_keep,
                   self.chk_safe_cache, self.chk_alloc, self.chk_wino, self.chk_migx,
                   self.chk_span, self.chk_debug_timing):
            wd.toggled.connect(self._on_settings_changed)
        self.chk_drba.toggled.connect(self._apply_drba_state)
        self.chk_migx.toggled.connect(self._apply_migx_state)
        self.chk_tiling.toggled.connect(self._apply_tiling_state)
        self.cmb_dedup_mode.currentIndexChanged.connect(self._apply_dedup_state)
        self.cmb_tile.currentIndexChanged.connect(self._on_settings_changed)
        self.cmb_edge_aa.currentIndexChanged.connect(self._on_settings_changed)
        self.spin_sharp.valueChanged.connect(self._on_settings_changed)
        self.spin_dedup_mse.valueChanged.connect(self._on_settings_changed)
        self.spin_dedup_mse_rife.valueChanged.connect(self._on_settings_changed)
        self.cmb_dedup_mode.currentIndexChanged.connect(self._on_settings_changed)
        self.cmb_yield.currentIndexChanged.connect(self._on_settings_changed)
        self.spin_gpu.valueChanged.connect(self._on_settings_changed)
        self.cmb_migx_tune.currentIndexChanged.connect(self._on_settings_changed)
        self.cmb_drba_div.currentIndexChanged.connect(self._on_settings_changed)

    def _tab_logs(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setUndoRedoEnabled(False)
        v.addWidget(self.log_view)
        self.tabs.addTab(w, "Logs")

    # ---------- settings ----------
    def _load_settings(self):
        d = self.settings.data
        for k in ("interpolate", "decompress", "denoise", "upscale"):
            name = d.get(f"{k}_model")
            combo = getattr(self, f"cmb_{k}")
            idx = next((i for i in range(combo.count()) if combo.itemData(i) == name), 0)
            combo.setCurrentIndex(idx)
            if f"use_{k}" in d:
                on = bool(d.get(f"use_{k}"))
            else:                       # settings written before the flag existed
                on = bool(name)
            getattr(self, f"chk_{k}").setChecked(on)
        self.factor_spin.setValue(float(d.get("interpolate_factor", 2.0)))
        self.res_spin.setValue(float(d.get("resolution_multiplier", 2.0)))
        e = d.get("encoder", {})
        self._select(self.cmb_video, e.get("video"))
        self._select(self.cmb_speed, e.get("speed"))
        qv = float(e.get("quality", 16.0))
        self.spin_quality.setRange(min(10.0, qv), max(40.0, qv))
        self.spin_quality.setValue(qv)
        self._select(self.cmb_container, e.get("container"))
        self._select(self.cmb_pixfmt, e.get("pix_fmt"))
        self._select(self.cmb_audio, e.get("audio"))
        self._select(self.cmb_abitrate, e.get("audio_bitrate"))
        self._select(self.cmb_sub, e.get("subtitle"))
        self.chk_tiling.setChecked(bool(d.get("tiling")))
        self._select(self.cmb_tile, str(d.get("tilesize", 512)))
        self.chk_ensemble.setChecked(bool(d.get("ensemble")))
        self.chk_drba.setChecked(bool(d.get("rife_drba", True)))
        try:
            _drv = int(d.get("rife_drba_div", 2) or 2)
        except (TypeError, ValueError):
            _drv = 4
        self._select(self.cmb_drba_div, str(_drv if _drv in (1, 2, 4) else 2))
        self._apply_drba_state()
        self.spin_gpu.setValue(float(d.get("pytorch_gpu_id", 0)))
        self.chk_keep.setChecked(bool(d.get("keep_intermediate", True)))
        self.chk_safe_cache.setChecked(bool(d.get("safe_mode_no_cache", False)))
        self.chk_alloc.setChecked(bool(d.get("alloc_expandable", False)))
        self.chk_wino.setChecked(bool(d.get("winograd_find", False)))
        self.chk_migx.setChecked(bool(d.get("use_migraphx", True)))
        self.chk_span.setChecked(bool(d.get("span_nhwc", True)))
        self.chk_debug_timing.setChecked(bool(d.get("debug_timing", False)))
        self._select(self.cmb_migx_tune, d.get("migx_tune", "default"))
        aa = float(d.get("edge_aa", 0.0) or 0.0)
        self._select(self.cmb_edge_aa, "關" if aa <= 0 else f"{aa:.2f}")
        self.spin_sharp.setValue(int(d.get("sharp", 100) or 0))
        self.spin_dedup_mse.setValue(int(d.get("dedup_mse", 20) or 0))
        self.spin_dedup_mse_rife.setValue(int(d.get("dedup_mse_rife", 1) or 0))
        self._select(self.cmb_dedup_mode, d.get("dedup_mode", "兩個"))
        yld = float(d.get("frame_yield_ms", 0.0) or 0.0)
        self._select(self.cmb_yield, "關 (0 ms)" if yld <= 0 else f"{yld:.0f} ms")
        self.preview_btn.setChecked(bool(d.get("preview_play", True)))
        self.chk_single.setChecked(bool(d.get("single_pass", False)))
        self._apply_single_mode()
        self._apply_upscale_state()
        self._apply_interp_state()
        self._apply_migx_state()
        self._apply_tiling_state()
        self._apply_dedup_state()
        self._apply_audio_state()
        self._apply_video_encoder_state()
        seg_sec = float(d.get("segment_seconds", 600) or 0)
        self._select(self.cmb_segment,
                     "0（不分段）" if seg_sec <= 0 else f"{int(round(seg_sec / 60.0))} 分鐘")

    @staticmethod
    def _select(combo, value):
        if value is None:
            return
        idx = combo.findText(str(value))
        if idx < 0:
            # legacy / hand-edited value not in the list: add it instead of
            # silently showing item 0 (keeps the saved value intact)
            combo.addItem(str(value))
            idx = combo.count() - 1
        combo.setCurrentIndex(idx)

    def _apply_interp_state(self):
        """Interpolate 未開 → factor 無意義，反灰（同開關一致）。"""
        on = self.chk_interpolate.isChecked()
        self.factor_spin.setEnabled(on)
        self.factor_spin.setToolTip("" if on else "Interpolate 未開 → 唔會插幀，呢個倍數唔生效")

    def _apply_upscale_state(self):
        """Resolution multiplier only means anything with an upscale model."""
        on = self.chk_upscale.isChecked()
        self.res_spin.setEnabled(on)
        self.res_spin.setToolTip("" if on else "upscale 未開 → 唔會放大，呢個倍數唔生效")

    def _apply_drba_state(self, on=None):
        """DRBA resolution only matters when DRBA is enabled."""
        if on is None:
            on = self.chk_drba.isChecked()
        self.cmb_drba_div.setEnabled(on)
        self.cmb_drba_div.setToolTip(
            ("" if on else "DRBA 未開 → 呢個解像度唔生效\n") +
            "DRBA 內部 flow/DRM 解像度：\n"
            "1 = 全解像度（最準，最慢）\n"
            "2 = 1/2 解像度（預設，平衡）\n"
            "4 = 1/4 解像度（最快，近似較多）"
        )

    def _apply_migx_state(self, on=None):
        if on is None:
            on = self.chk_migx.isChecked()
        self.cmb_migx_tune.setEnabled(on)
        self.cmb_migx_tune.setToolTip("" if on else "MIGraphX 未開 → 調優選項唔生效")
        if hasattr(self, "chk_span"):
            self.chk_span.setEnabled(on)
            if on:
                self.chk_span.setToolTip(
                    "自訂 HIP SPAN NHWC upscaler：\n"
                    "只支援 1280×720 輸入＋AnimeJaNai Balanced SPAN ONNX（8×64）\n"
                    "其他解像度／模型／結構不符 → 自動 fallback MIGX\n"
                    "MIGraphX 未開時此選項唔生效")
            else:
                self.chk_span.setToolTip("MIGraphX 未開 → span_nhwc 唔生效（fallback torch fp16）")

    def _apply_tiling_state(self, on=None):
        if on is None:
            on = self.chk_tiling.isChecked()
        self.cmb_tile.setEnabled(on)
        self.cmb_tile.setToolTip("" if on else "Tiling 未開 → 磚大細唔生效")

    def _apply_dedup_state(self, *_):
        mode = self.cmb_dedup_mode.currentText()
        up_on = mode in ("只放大", "兩個")
        rife_on = mode in ("只補幀", "兩個")
        self.spin_dedup_mse.setEnabled(up_on)
        self.spin_dedup_mse_rife.setEnabled(rife_on)
        self.spin_dedup_mse_rife.setToolTip(
            ("" if rife_on else f"Dedup 模式「{mode}」→ 補幀門檻唔生效\n") +
            "補幀（RIFE）階段專用的重複門檻（1/4 luma MSE，同放大門檻分開）：\n"
            "0 = 唔 dedup 補幀\n"
            "1 = 最嚴格（只跳幾乎完全相同）\n"
            "3 = 約同放大門檻一致\n"
            "數值越細越保守")
        self.spin_dedup_mse.setToolTip(
            ("" if up_on else f"Dedup 模式「{mode}」→ 放大門檻唔生效\n") +
            "Dedup MSE 閾值（duplicate 幀偵測）：\n"
            "0 = 關（唔 skip duplicate）\n"
            "5 = 極嚴格（幾乎零 ghosting，可跳少）\n"
            "10 = 安全（diff ~3/255，難見 ghosting）\n"
            "20 = 較寬（可跳多啲，ghosting 風險升）\n"
            "50 = 寬（可跳極多，ghosting 風險高）")

    def _apply_audio_state(self, *_):
        copy = self.cmb_audio.currentText() == "copy_audio"
        self.cmb_abitrate.setEnabled(not copy)
        self.cmb_abitrate.setToolTip("" if not copy else "音訊 copy（唔重新編碼）→ bitrate 唔生效")

    def _apply_video_encoder_state(self, *_):
        amf = self.cmb_video.currentText().endswith("_amf")
        if amf:
            self.lbl_quality.setText("Video Quality (QP)")
            self.spin_quality.setRange(0.0, 51.0)
            tip = "AMF 用 QP 0–51（數字細 = 高畫質；av1_amf ≈32、hevc_amf ≈14 約等於 x265 CRF16）"
            self.lbl_quality.setToolTip(tip)
            self.spin_quality.setToolTip(tip)
            self.cmb_pixfmt.setToolTip("AMF 會自動用 p010le（呢個選項會被覆蓋）")
        else:
            self.lbl_quality.setText("Video Quality (CRF)")
            cur = float(self.spin_quality.value())
            self.spin_quality.setRange(min(10.0, cur), max(40.0, cur))
            self.lbl_quality.setToolTip("")
            self.spin_quality.setToolTip("")
            self.cmb_pixfmt.setToolTip("")

    def _apply_single_mode(self, on=None):
        """單段模式：只用插幀 + 放大（B1/B2 路線），隱藏 Decompress / Denoise 兩行。"""
        if on is None:
            on = self.chk_single.isChecked()
        for key in ("decompress", "denoise"):
            for wdg in getattr(self, "_stage_rows", {}).get(key, []):
                wdg.setVisible(not on)
            if on:
                getattr(self, f"chk_{key}").setChecked(False)   # 唔用修復 model
        if not getattr(self, "_loading", False):
            try:
                self.log("[ui] 單段模式：%s（只跑插幀 + 放大）" % ("開，已隱藏並關閉 Decompress / Denoise"
                                                                  if on else "關，修復 model 可再選"))
            except Exception:  # noqa: BLE001
                pass

    def _on_settings_changed(self):
        if getattr(self, "_loading", False):
            return
        d = self.settings.data
        for k in ("interpolate", "decompress", "denoise", "upscale"):
            d[f"{k}_model"] = getattr(self, f"cmb_{k}").currentData()
            d[f"use_{k}"] = bool(getattr(self, f"chk_{k}").isChecked())
        d["interpolate_factor"] = int(round(self.factor_spin.value()))
        d["resolution_multiplier"] = round(self.res_spin.value(), 1)
        d["encoder"] = {
            "video": self.cmb_video.currentText(), "speed": self.cmb_speed.currentText(),
            "quality": round(self.spin_quality.value(), 1),
            "container": self.cmb_container.currentText(),
            "pix_fmt": self.cmb_pixfmt.currentText(),
            "audio": self.cmb_audio.currentText(),
            "audio_bitrate": self.cmb_abitrate.currentText(),
            "subtitle": self.cmb_sub.currentText(),
        }
        d["tiling"] = self.chk_tiling.isChecked()
        d["tilesize"] = int(self.cmb_tile.currentText())
        d["ensemble"] = self.chk_ensemble.isChecked()
        d["rife_drba"] = self.chk_drba.isChecked()
        d["rife_drba_div"] = int(self.cmb_drba_div.currentText())
        d["pytorch_gpu_id"] = int(self.spin_gpu.value())
        d["keep_intermediate"] = self.chk_keep.isChecked()
        d["safe_mode_no_cache"] = self.chk_safe_cache.isChecked()
        d["alloc_expandable"] = self.chk_alloc.isChecked()
        d["winograd_find"] = self.chk_wino.isChecked()
        d["use_migraphx"] = self.chk_migx.isChecked()
        d["migx_tune"] = self.cmb_migx_tune.currentText()
        d["span_nhwc"] = self.chk_span.isChecked()
        d["debug_timing"] = self.chk_debug_timing.isChecked()
        txt = self.cmb_edge_aa.currentText()
        d["edge_aa"] = 0.0 if txt == "關" else float(txt)
        d["sharp"] = int(self.spin_sharp.value())
        d["dedup_mse"] = int(self.spin_dedup_mse.value())
        d["dedup_mse_rife"] = int(self.spin_dedup_mse_rife.value())
        d["dedup_mode"] = self.cmb_dedup_mode.currentText()
        ytxt = self.cmb_yield.currentText()
        d["frame_yield_ms"] = 0.0 if ytxt.startswith("關") else float(ytxt.split()[0])
        d["preview_play"] = self.preview_btn.isChecked()
        d["single_pass"] = self.chk_single.isChecked()
        d["segment_seconds"] = _seg_seconds(self.cmb_segment.currentText())
        # debounce disk writes + info refresh (300 ms) so spinbox drags stay smooth
        self._apply_timer.start()
        self._refresh_info()

    def _apply_settings(self):
        try:
            self.settings.save()
        except OSError as e:  # noqa: BLE001
            self.log(f"[settings] save failed: {e}")

    def reset_defaults(self):
        """還原預設設定（保留 last_jobs 工作紀錄）。"""
        import copy
        from .settings import DEFAULTS
        keep_jobs = self.settings.data.get("last_jobs", [])
        self._loading = True
        try:
            self.settings.data = copy.deepcopy(DEFAULTS)
            self.settings.data["last_jobs"] = keep_jobs
            self._load_settings()
        finally:
            self._loading = False
        self._apply_settings()
        self._refresh_info()
        self.log("[ui] 已還原預設設定")

    # ---------- actions ----------
    def log(self, s):
        self.log_view.appendPlainText(s)
        self._file_log(s)

    def _file_log(self, s):
        """Persistent debug log (rve_lite.log next to app). AI reads for debugging.
        Rotate at 256KB (keeps .log + .log.1) to avoid context overflow."""
        try:
            from datetime import datetime
            p = os.path.join(APP_DIR, "rve_lite.log")
            if os.path.isfile(p) and os.path.getsize(p) > 256 * 1024:
                try:
                    os.replace(p, p + ".1")
                except OSError:
                    pass
            with open(p, "a", encoding="utf-8") as f:
                f.write(datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " " + s + "\n")
        except OSError:
            pass

    def pick_input(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Input File", "",
            "Video Files (*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.ts);;All Files (*)")
        if not path:
            return
        self.current_input = path
        self.ed_input.setText(path)
        self.ed_output_dir.setText(os.path.dirname(os.path.abspath(path)))
        if path in self._probe_cache:
            self._refresh_info()
            return
        # probe in a background thread so the window never blocks on a big file
        def work(p=path):
            try:
                info = pipeline.fu.probe(p)
                info["path"] = p
                self._probe_cache[p] = info
            except Exception as e:  # noqa: BLE001
                self._probe_cache[p] = None
                self.log(f"[probe] {e}")
            self.probe_done.emit()
        threading.Thread(target=work, daemon=True).start()

    def _on_tab_changed(self, idx):
        # Re-scan the MIOpen cache every time the Advanced tab is shown, so
        # the size label never needs a tab rebuild to be current.
        if self.tabs.widget(idx) is getattr(self, "_adv_page", None):
            self._refresh_cache_label()

    def _refresh_cache_label(self):
        info = caches.cache_info()
        if not info["exists"]:
            self.lbl_cache.setText(f"MIOpen 快取：未建立（{info['path']}）")
            return
        mb = info["bytes"] / 1e6
        self.lbl_cache.setText(
            f"MIOpen 快取：{mb:.1f} MB / {info['files']} 檔（{info['path']}）")

    def clear_miopen_cache(self):
        if QMessageBox.question(self, "清除快取",
                                "確定清空 MIOpen kernel 快取？\n下次 render 會重新調優（會慢少少，但可用）") \
                != QMessageBox.StandardButton.Yes:
            return
        freed = caches.clear_cache(self.log)
        self._refresh_cache_label()
        QMessageBox.information(self, "清除快取", f"已清空 {freed / 1e6:.1f} MB")

    def quick_test10s(self):
        """Render the first 10 s of the current input to validate an overclock."""
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "RVE-Lite",
                                    "render 進行中，唔可以試跑。\n請等佢完成，或先按 Stop。")
            self.log("[quicktest] 已拒絕：render 進行中")
            return
        if not self.current_input:
            QMessageBox.information(self, "RVE-Lite", "先揀一條輸入影片")
            return
        self.log("[quicktest] 剪 10 秒測試片…")
        tmp = os.path.join(APP_DIR, "quicktest_in.mkv")
        try:
            subprocess.run([pipeline.fu.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                            "-t", "10", "-i", self.current_input, "-an", "-sn", "-c", "copy", tmp],
                           check=True)
        except Exception as e:  # noqa: BLE001
            self.log(f"[quicktest] cut failed: {e}")
            return
        cfg = self.settings.data
        try:
            man = pipeline.prepare(tmp, cfg, job_dir=os.path.join(APP_DIR, "quicktest_job"))
        except Exception as e:  # noqa: BLE001
            self.log(f"[quicktest] prepare failed: {e}")
            return
        # do NOT touch self.queue_manifests: the 10 s test run leaves the
        # user's render queue (and table) intact
        self.log("[quicktest] 開始 10 秒試跑（超頻唔穩會即刻出錯）")
        self.start_render([(man, cfg)])

    def _refresh_info(self):
        if not self.current_input:
            return
        info = self._probe_cache.get(self.current_input)
        if not info:
            return
        try:
            for k, val in _info_rows(info, self.settings.data):
                if k in self.info_labels:
                    self.info_labels[k].setText(val)
        except Exception as e:  # noqa: BLE001
            self.log(f"[info] {e}")

    def _confirm_duplicate(self, path, reason):
        """True = go ahead. Asks when the file is already queued / already rendered."""
        r = QMessageBox.question(
            self, "RVE-Lite",
            os.path.basename(path) + "\n\n" + reason + "\n\n要唔要照樣加入？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r != QMessageBox.Yes:
            self.log(f"[queue] 已取消（{reason}）：{os.path.basename(path)}")
            return False
        return True

    def add_to_queue(self):
        if not self.current_input:
            QMessageBox.warning(self, "RVE-Lite", "請先揀輸入檔案")
            return
        # 防止「撳兩次」加咗兩次：先檢查隊列，再檢查係唔係已經有輸出
        if pipeline.norm_path(self.current_input) in pipeline.queued_inputs(self.queue_manifests):
            if not self._confirm_duplicate(self.current_input, "呢個檔案已經在 Render Queue 裏面"):
                return
        elif pipeline.already_rendered(self.current_input):
            if not self._confirm_duplicate(self.current_input, "已經有完成嘅輸出檔"):
                return
        try:
            man = pipeline.prepare(self.current_input, self.settings)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "RVE-Lite", f"Prepare failed:\n{e}")
            return
        self.queue_manifests.append((man, json.loads(json.dumps(self.settings.data))))
        row = self.table.rowCount()
        self.table.insertRow(row)
        it0 = QTableWidgetItem(os.path.basename(man["input"]))
        it0.setData(Qt.UserRole, str(man["job_dir"]))
        self.table.setItem(row, 0, it0)
        self.table.setItem(row, 1, QTableWidgetItem("0%"))
        self.table.setItem(row, 2, QTableWidgetItem(f"0/{len(man['segments'])}"))
        self.table.setItem(row, 3, QTableWidgetItem("queued"))
        d = self.settings.data
        jobs = [j for j in d.get("last_jobs", []) if j.get("job_dir") != man["job_dir"]]
        jobs.append({"job_dir": man["job_dir"], "input": man["input"], "state": "prepared"})
        d["last_jobs"] = jobs[-20:]
        self.settings.save()
        # a fresh queue shouldn't inherit the previous job's status/progress
        if not (self.worker and self.worker.isRunning()):
            self.lbl_status.setText("Status: Idle")
            self.lbl_eta.setText("ETA: ")
            self.progress.setValue(0)

    def manual_resume(self):
        """Point the app at a job folder when auto-detection misses it."""
        d = QFileDialog.getExistingDirectory(self, "揀 job 資料夾（內含 job.json）")
        if not d:
            return
        jp = os.path.join(d, "job.json")
        if not os.path.isfile(jp):
            QMessageBox.warning(self, "RVE-Lite", "呢個資料夾冇 job.json：\n" + d)
            return
        try:
            man = pipeline.load(d)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "RVE-Lite", "讀取 job.json 失敗：\n" + str(e))
            return
        cfg = man.get("settings") or self.settings.data
        done = sum(1 for sg in man.get("segments", []) if sg.get("b") == "done")
        total = len(man.get("segments", []))
        self.queue_manifests.append((man, cfg))
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem("[續跑] " + os.path.basename(man.get("input", d))))
        self.table.setItem(row, 1, QTableWidgetItem("續跑"))
        self.table.setItem(row, 2, QTableWidgetItem(f"{done}/{total}"))
        self.table.setItem(row, 3, QTableWidgetItem("queued"))
        self.log(f"[resume] 手動加入：{d}（已完成 {done}/{total} 段）")
        self.start_render()

    def add_folder_to_queue(self):
        """Folder mode: queue every video in a folder, lazily prepared in order."""
        folder = QFileDialog.getExistingDirectory(self, "揀一個資料夾（裏面全部影片）")
        if not folder:
            return
        vids = pipeline.list_videos(folder)
        if not vids:
            QMessageBox.information(self, "RVE-Lite", "呢個資料夾冇影片檔")
            return
        cfg = json.loads(json.dumps(self.settings.data))
        added = skipped = 0
        in_queue = pipeline.queued_inputs(self.queue_manifests)
        for path in vids:
            if pipeline.norm_path(path) in in_queue:
                skipped += 1
                self.log(f"[queue] 跳過（已在隊列）：{os.path.basename(path)}")
                continue
            if pipeline.already_rendered(path):
                skipped += 1
                self.log(f"[queue] 跳過（已有輸出）：{os.path.basename(path)}")
                continue
            self.queue_manifests.append((path, cfg))
            row = self.table.rowCount()
            self.table.insertRow(row)
            it0 = QTableWidgetItem(os.path.basename(path))
            it0.setData(Qt.UserRole, str(path))
            self.table.setItem(row, 0, it0)
            self.table.setItem(row, 1, QTableWidgetItem("待處理"))
            self.table.setItem(row, 2, QTableWidgetItem("—"))
            self.table.setItem(row, 3, QTableWidgetItem("queued"))
            added += 1
        self.log(f"[queue] 資料夾：{added} 個加入，{skipped} 個已有輸出跳過")
        if added and not (self.worker and self.worker.isRunning()):
            self.lbl_status.setText("Status: Idle")
            self.lbl_eta.setText("ETA: ")
            self.progress.setValue(0)

    def start_render(self, manifests=None):
        if self.worker and self.worker.isRunning():
            return
        qms = manifests if manifests is not None else self.queue_manifests
        if not qms:
            QMessageBox.information(self, "RVE-Lite", "Render Queue 係空的（先 Add to Render Queue）")
            return
        self._job_plan = None          # the worker reports it when each job starts
        self._seg_done = 0
        self._seg_t0 = None
        self.stop_flag.clear()
        self.worker = PipelineWorker(list(qms), self.stop_flag)
        self.worker.log.connect(self.log)
        self.worker.progress.connect(self._on_progress)
        self.worker.plan.connect(self._on_plan)
        self.worker.finished_job.connect(self._on_job_done)
        self.worker.failed.connect(self._on_job_failed)
        self.worker.dedup_rate.connect(self._on_dedup_rate)
        self.worker.job_started.connect(self._on_job_started)
        self.lbl_status.setText("Status: Running")
        self.worker.start()

    def stop_render(self):
        """Stop the current render — asks first, and does nothing when idle."""
        w = self.worker
        running = bool(w is not None and hasattr(w, "isRunning") and w.isRunning())
        if not running:
            self.lbl_status.setText("Status: Idle")
            QMessageBox.information(self, "RVE-Lite", "而家冇進行中嘅 render。")
            return
        ans = QMessageBox.question(
            self, "RVE-Lite",
            "確定要停止 render 嗎？\n\n"
            "· 今次進度會保存，之後開 app 可以續跑\n"
            "· 按「取消」＝繼續 render",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)   # 預設 = 取消
        if ans != QMessageBox.Yes:
            self.log("[stop] 已取消停止，繼續 render")
            return
        self.stop_flag.set()
        self.lbl_status.setText("Status: Stopping…（等本幀完成）")
        self.log("[stop] 使用者確認停止，進度已保存")

    def _on_job_started(self, job_dir):
        self._preview_job_dir = job_dir
        self._preview_pos = (0, 0)
        self._preview_out_fps = 0.0
        for q in self.queue_manifests:
            man = self._queue_man(q)
            if isinstance(man, dict) and man.get("job_dir") == job_dir:
                m = re.search(r"(\d+)fps", str(man.get("output", "")))
                if m:
                    self._preview_out_fps = float(m.group(1))
                break
        if not self._preview_timer.isActive():
            self._preview_timer.start()

    def _grab_preview(self):
        """RVE-style live preview: sample the newest frame already written to disk.

        Decoding runs in plain ffmpeg (CPU only) so it never touches the dGPU
        that is busy rendering.
        """
        if not (self.worker and self.worker.isRunning()) or not self._preview_job_dir:
            self._preview_timer.stop()
            return
        if self._preview_busy or not self._preview_out_fps:
            return
        path = pipeline._newest_intermediate(self._preview_job_dir)
        if not path:
            return
        seg_frames, _total = (self._job_plan or (0, 0))
        idx, frame = self._preview_pos
        t = (idx * seg_frames + frame) / self._preview_out_fps
        if t <= 0:
            t = 0.05
        self._preview_busy = True

        def work(t=t, path=path):
            data = None
            try:
                # nice 19 + single thread: the preview grab must never steal
                # CPU time from the render's x265 encoder (invoke /usr/bin/nice
                # instead of preexec_fn, which is unsafe in a threaded process)
                cmd = ["nice", "-n", "19", pipeline.fu.FFMPEG,
                       "-hide_banner", "-loglevel", "error", "-threads", "1",
                       "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
                       "-vf", "scale=640:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"]
                r = subprocess.run(cmd, capture_output=True, timeout=15)
                if r.returncode == 0 and r.stdout:
                    data = r.stdout
            except Exception:  # noqa: BLE001
                data = None
            self.preview_frame.emit(data)

        threading.Thread(target=work, daemon=True).start()

    def _show_preview_frame(self, data):
        self._preview_busy = False
        if not data:
            return
        pm = QPixmap()
        if not pm.loadFromData(data):
            return
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setPixmap(
            pm.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _on_plan(self, seg_frames, total):
        self._job_plan = (int(seg_frames), int(total))

    def _on_dedup_rate(self, rate_str):
        self.lbl_dedup.setText(f"Dedup 命中率: {rate_str}%")

    def _on_progress(self, fps, frame, eta, idx=0, total=0, stage=""):
        self._preview_pos = (int(idx), int(frame))
        self.lbl_fps.setText(f"FPS: {fps}")
        if isinstance(eta, (int, float)):
            # native engine passes elapsed seconds; the plan gives the real ETA
            seg_frames, _ = (self._job_plan or (0, 0))
            if seg_frames and frame > 0:
                remain = max(0.0, float(eta) * (seg_frames - frame) / frame)
                self.lbl_eta.setText(f"ETA(本段): {remain:.0f}s")
            else:
                self.lbl_eta.setText(f"已用: {float(eta):.0f}s")
        else:
            self.lbl_eta.setText(f"ETA(本段): {eta}")   # backend path passes a ready string
        if not self._job_plan or not total:
            self.progress.setMaximum(max(1, frame + 10))
            self.progress.setValue(frame)
            return
        seg_frames, _ = self._job_plan
        within = min(1.0, frame / float(seg_frames))
        global_frac = (idx + within) / float(total)
        self.progress.setMaximum(1000)
        self.progress.setValue(int(global_frac * 1000))
        self.lbl_status.setText(
            f"Status: Running · 段 {idx + 1}/{total} · {stage} {within * 100:.0f}%")

    def _on_job_done(self, job_dir, state):
        self._preview_timer.stop()
        paused = not state.startswith("done")
        self.lbl_status.setText("Status: " + ("Paused" if paused else "Done"))
        if not paused:
            # clear the stale per-segment numbers so the bar does not read "Done · 4%"
            self.progress.setMaximum(1000)
            self.progress.setValue(1000)
            self.lbl_fps.setText("FPS: —")
            self.lbl_eta.setText("ETA(本段): —")
        if state.startswith("done:"):
            out = state.split("done:", 1)[1]
            self.log(f"[ok] {out}")
            if self.preview_btn.isChecked():
                self._try_play(out)
            d = self.settings.data
            for j in d.get("last_jobs", []):
                if j.get("job_dir") == job_dir:
                    j["state"] = "done"
            self.settings.save()
            self._mark_row(job_dir, "done")
            self.queue_manifests = [q for q in self.queue_manifests
                                    if not self._queue_matches(q, job_dir)]

    def _on_job_failed(self, job_dir, msg):
        self._preview_timer.stop()
        self.lbl_status.setText("Status: Failed")
        self._mark_row(job_dir, "failed")
        hint = ""
        if "輸入檔唔見咗" in msg or "最終輸出檔" in msg:
            hint = "\n\n視訊可能已經 render 好，檔放返原位再按 Start 就只會重做最後一步。"
        QMessageBox.critical(self, "RVE-Lite", f"Render failed:\n{msg}{hint}")

    @classmethod
    def _queue_key(cls, q):
        man = cls._queue_man(q)
        if isinstance(man, dict):
            return str(man.get("job_dir", ""))
        return str(man or "")

    def remove_selected_queue(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "RVE-Lite",
                                    "render 進行中，唔可以移除隊列。\n請先按 Stop，等佢停咗再改。")
            return
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows:
            QMessageBox.information(self, "RVE-Lite", "先喺表入面揀要移除嘅行")
            return
        keys = set()
        for r in rows:
            it = self.table.item(r, 0)
            if it is not None:
                keys.add(it.data(Qt.UserRole))
            self.table.removeRow(r)
        before = len(self.queue_manifests)
        if keys:
            self.queue_manifests = [q for q in self.queue_manifests
                                    if self._queue_key(q) not in keys]
        self.log(f"[queue] 已移除 {len(rows)} 行（隊列 {before} → {len(self.queue_manifests)}）")

    def clear_queue(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "RVE-Lite",
                                    "render 進行中，唔可以清空隊列。\n請先按 Stop，等佢停咗再清。")
            return
        if not self.queue_manifests and self.table.rowCount() == 0:
            return
        ans = QMessageBox.question(self, "RVE-Lite", "確定清空成個 Render Queue？",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        self.queue_manifests = []
        self.table.setRowCount(0)
        self.lbl_status.setText("Status: Idle")
        self.log("[queue] 已清空隊列")

    @staticmethod
    def _queue_man(q):
        """Queue entries are (manifest, cfg) or, in folder mode, (path, cfg)."""
        return q[0] if isinstance(q, tuple) and len(q) == 2 else q

    def _queue_matches(self, q, job_dir):
        man = self._queue_man(q)
        if isinstance(man, dict):
            return man.get("job_dir") == job_dir
        # folder mode: job_dir was created by prepare() from this source path
        try:
            return pipeline.norm_path(pipeline.load(job_dir).get("input", "")) == pipeline.norm_path(str(man))
        except Exception:  # noqa: BLE001 - best effort
            return False

    def _mark_row(self, job_dir, text):
        """Reflect a job result in the queue table (best effort)."""
        try:
            target = os.path.normcase(os.path.abspath(job_dir))
            for r in range(self.table.rowCount()):
                item = self.table.item(r, 0)
                if item is None:
                    continue
                for q in self.queue_manifests:
                    man = self._queue_man(q)
                    if isinstance(man, dict):
                        if os.path.normcase(os.path.abspath(str(man.get("job_dir", "")))) != target:
                            continue
                        inp = str(man.get("input", ""))
                    else:              # folder mode (path, cfg): match by file name
                        inp = str(man)
                    if os.path.basename(inp) and os.path.basename(inp) in item.text():
                        self.table.setItem(r, 3, QTableWidgetItem(text))
                        return
        except Exception:  # noqa: BLE001 - table cosmetics must never break a run
            pass

    def _try_play(self, path):
        try:
            from PySide6.QtMultimedia import QMediaPlayer
            from PySide6.QtMultimediaWidgets import QVideoWidget
            from PySide6.QtCore import QUrl
        except Exception:  # noqa: BLE001
            self.log("[preview] QtMultimedia 不可用，跳過播放")
            return
        try:
            # keep the player + its window alive on self (a local QVideoWidget
            # would be garbage-collected the moment this method returns)
            if getattr(self, "_video_widget", None) is None:
                self._video_widget = QVideoWidget()
                self._video_widget.setWindowTitle("RVE-Lite 預覽")
                self._video_widget.resize(960, 540)
                self._player = QMediaPlayer()
                self._player.setVideoOutput(self._video_widget)
            self.player = self._player
            if self._player.playbackState() != QMediaPlayer.PlaybackState.StoppedState:
                self._player.stop()
            self._player.setSource(QUrl.fromLocalFile(path))
            self._video_widget.show()
            self._video_widget.raise_()
            self._player.play()
        except Exception as e:  # noqa: BLE001
            self.log(f"[preview] {e}")

    def _offer_resume(self):
        d = self.settings.data
        pend = []
        for j in d.get("last_jobs", []):
            jd = j.get("job_dir", "")
            if os.path.isfile(os.path.join(jd, "job.json")):
                try:
                    man = pipeline.load(jd)
                except Exception:  # noqa: BLE001
                    continue
                if man.get("state") != "done":
                    pend.append(man)
        if not pend:
            return
        ans = QMessageBox.question(self, "RVE-Lite",
                                   f"發現 {len(pend)} 個未完成嘅 render，要唔要繼續？")
        if ans == QMessageBox.StandardButton.Yes:
            for man in pend:
                self.queue_manifests.append((man, man.get("settings", self.settings.data)))
                row = self.table.rowCount()
                self.table.insertRow(row)
                it0 = QTableWidgetItem(os.path.basename(man["input"]))
                it0.setData(Qt.UserRole, str(man.get("job_dir", "")))
                self.table.setItem(row, 0, it0)
                self.table.setItem(row, 1, QTableWidgetItem("resume"))
                self.table.setItem(row, 2, QTableWidgetItem("?"))
                self.table.setItem(row, 3, QTableWidgetItem("queued"))
            self.start_render()


def run(selftest=False):
    app = QApplication.instance() or QApplication([])
    w = MainWindow(selftest=selftest)
    w.show()
    if selftest:
        QTimer.singleShot(1200, app.quit)
    rc = app.exec()
    if selftest:
        print("ui ok")
    return rc
