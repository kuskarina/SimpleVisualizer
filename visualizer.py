#!/usr/bin/env python3
"""Real-time audio visualizer using sounddevice + numpy + pyqtgraph.

Shows four bars: Bass, Mid, Treble, Volume.

Run: python visualizer.py
"""
from collections import deque
import sys
import math
import argparse
import platform
import textwrap
import numpy as np
import time
import os
import glob


def diagnose_portaudio():
    """Print platform-specific instructions to install PortAudio."""
    system = platform.system()
    msg = []
    if system == 'Linux':
        msg.append("On Debian/Ubuntu: sudo apt install -y libportaudio2 portaudio19-dev build-essential python3-dev")
        msg.append("On Fedora: sudo dnf install -y portaudio portaudio-devel @development-tools python3-devel")
        msg.append("On Arch: sudo pacman -Syu portaudio")
        msg.append("Or use conda: conda install -c conda-forge python-sounddevice")
    elif system == 'Darwin':
        msg.append("On macOS with Homebrew: brew install portaudio")
        msg.append("Or use conda: conda install -c conda-forge python-sounddevice")
    elif system == 'Windows':
        msg.append("On Windows, install the binary wheel via pip (should work) or use conda: conda install -c conda-forge python-sounddevice")
        msg.append("If pip fails, install Microsoft Visual C++ Build Tools and retry.")
    else:
        msg.append("Install PortAudio for your platform and reinstall the 'sounddevice' package.")

    print("\nPortAudio (native) not found. Try one of the following depending on your OS:")
    for m in msg:
        print("  -", m)


try:
    import sounddevice as sd
except OSError as e:
    print("PortAudio library not found (required by sounddevice):", e)
    diagnose_portaudio()
    sys.exit(1)
except Exception as e:
    print("Missing dependency 'sounddevice'. Install with: pip install sounddevice")
    raise

try:
    from pyqtgraph.Qt import QtCore, QtWidgets, QtGui
    import pyqtgraph as pg
except Exception:
    print("Missing dependency 'pyqtgraph' or PyQt5. Install with: pip install pyqtgraph PyQt5")
    raise

# Configuration
BLOCK_SIZE = 8192           # audio frames per callback (increased to reduce callback frequency)
N_FFT = BLOCK_SIZE          # FFT size (use power of two >= BLOCK_SIZE). Keep N_FFT equal to BLOCK_SIZE for consistent time/freq alignment.
UPDATE_MS = 50              # UI update interval (ms) (slower updates reduce CPU pressure)
SMOOTH_ALPHA = 0.4          # EMA smoothing alpha (0..1), higher = faster

# Frequency bands (Hz)
BASS_RANGE = (20, 250)
MID_RANGE = (250, 2000)
TREBLE_RANGE = (2000, 8000)


class AudioBuffer:
    def __init__(self, max_frames=16 * BLOCK_SIZE):
        self.buf = deque()
        self.max_frames = max_frames

    def add(self, data):
        # data: numpy array (frames, channels) or (frames,)
        self.buf.append(data.copy())
        # trim
        total = sum(x.shape[0] for x in self.buf)
        while total > self.max_frames:
            removed = self.buf.popleft()
            total -= removed.shape[0]

    def get_recent(self, n_samples):
        # return last n_samples as 1-d numpy array (mono)
        if not self.buf:
            return np.zeros(n_samples, dtype=np.float32)
        parts = []
        total = 0
        # iterate from right (newest)
        for chunk in reversed(self.buf):
            parts.append(chunk)
            total += chunk.shape[0]
            if total >= n_samples:
                break
        parts = list(reversed(parts))
        data = np.concatenate(parts, axis=0)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if data.shape[0] < n_samples:
            pad = np.zeros(n_samples - data.shape[0], dtype=data.dtype)
            data = np.concatenate([pad, data])
        else:
            data = data[-n_samples:]
        return data.astype(np.float32)


def band_energy(fft_magnitude, freqs, low, high):
    # sum (or mean) of magnitudes in freq range
    idx = np.where((freqs >= low) & (freqs < high))[0]
    if idx.size == 0:
        return 0.0
    return float(np.mean(fft_magnitude[idx]))


class VisualizerApp:
    def __init__(self, device=None):
        # create QApplication early to ensure any threads started later are compatible with Qt
        try:
            self.app = QtWidgets.QApplication([])
        except Exception:
            # if creating the QApplication fails here, we'll create it later as a fallback
            self.app = None
        # audio
        try:
            default = sd.query_devices(kind='input')
            self.samplerate = int(default['default_samplerate'])
        except Exception:
            # fallback
            self.samplerate = 44100

        self.audio_buffer = AudioBuffer(max_frames=8 * BLOCK_SIZE)

        # device can be an index or a substring of the device name
        sd_device = None
        if device is not None:
            # allow integer indices
            try:
                sd_device = int(device)
            except Exception:
                # try to match by name substring
                all_devs = sd.query_devices()
                matches = [i for i, d in enumerate(all_devs) if device.lower() in d['name'].lower()]
                if matches:
                    sd_device = matches[0]
                else:
                    print(f"Requested device '{device}' not found; using default device.")
        else:
            # Auto-select a sensible input device when none specified.
            try:
                all_devs = sd.query_devices()
                name_l = lambda d: d.get('name','').lower()
                # prefer monitor/loopback devices (so we can capture system output when available)
                monitor_keywords = ('monitor', 'loopback', 'stereo mix', 'stereo_mix', 'wds0')
                monitors = [ (i,d) for i,d in enumerate(all_devs)
                             if d.get('max_input_channels',0) > 0 and any(k in name_l(d) for k in monitor_keywords) ]
                if monitors:
                    sd_device, dev_info = monitors[0]
                    print(f"Auto-selected monitor device [{sd_device}] {dev_info.get('name')}")
                else:
                    # fall back to default input device if available
                    try:
                        default_in = sd.query_devices(kind='input')
                        # try to use sd.default.device if it points to an index
                        dcfg = getattr(sd, 'default', None)
                        picked = None
                        if dcfg is not None:
                            try:
                                dev_idx = sd.default.device
                                if isinstance(dev_idx, (list, tuple)) and dev_idx[0] is not None:
                                    picked = dev_idx[0]
                                elif isinstance(dev_idx, int):
                                    picked = dev_idx
                            except Exception:
                                picked = None
                        if picked is not None:
                            sd_device = picked
                            try:
                                di = sd.query_devices(sd_device)
                                print(f"Auto-selected default input device [{sd_device}] {di.get('name')}")
                            except Exception:
                                pass
                        else:
                            # otherwise choose the first input-capable device
                            inputs = [ (i,d) for i,d in enumerate(all_devs) if d.get('max_input_channels',0) > 0 ]
                            if inputs:
                                sd_device, dev_info = inputs[0]
                                print(f"Auto-selected input device [{sd_device}] {dev_info.get('name')}")
                    except Exception:
                        # as a last resort, choose the first device with input channels
                        inputs = [ (i,d) for i,d in enumerate(all_devs) if d.get('max_input_channels',0) > 0 ]
                        if inputs:
                            sd_device, dev_info = inputs[0]
                            print(f"Auto-selected input device [{sd_device}] {dev_info.get('name')}")
            except Exception as e:
                print("Warning: couldn't query devices for auto-selection:", e)

        # Validate device capabilities and choose channels and samplerate
        try:
            # Try querying as input device
            dev_info = sd.query_devices(sd_device)
            max_ch = int(dev_info.get('max_input_channels', 0))
            if max_ch <= 0:
                # selected device is not an input device; try to find a monitor/source device
                print(f"Selected device '{dev_info.get('name')}' is not an input device.")
                all_devs = sd.query_devices()
                monitors = [ (i,d) for i,d in enumerate(all_devs) if d.get('max_input_channels',0) > 0 and 'monitor' in d.get('name','').lower() ]
                if monitors:
                    sd_device, dev_info = monitors[0]
                    max_ch = int(dev_info.get('max_input_channels', 1))
                    print(f"Auto-selected monitor device [{sd_device}] {dev_info.get('name')}")
                else:
                    # no monitor found; try to find any input-capable device
                    inputs = [ (i,d) for i,d in enumerate(all_devs) if d.get('max_input_channels',0) > 0 ]
                    if inputs:
                        sd_device, dev_info = inputs[0]
                        max_ch = int(dev_info.get('max_input_channels', 1))
                        print(f"Auto-selected input device [{sd_device}] {dev_info.get('name')}")
                    else:
                        raise ValueError("No input-capable audio devices were found on the system.")

            channels = min(2, max_ch)
            # choose samplerate supported by device (fallback to previously-determined samplerate)
            try:
                samplerate = int(dev_info.get('default_samplerate', self.samplerate))
            except Exception:
                samplerate = self.samplerate
            self.samplerate = samplerate
            if channels < 2:
                print(f"Device '{dev_info.get('name')}' supports {max_ch} channel(s). Using channels={channels}.")
        except Exception as e:
            print("Warning: couldn't query/validate device, using defaults:", e)
            # Fall back to default device and conservative assumptions
            channels = 1
            sd_device = None

        # Open stream with validated channels, attempt mono fallback on failure
        try:
            self.stream = sd.InputStream(device=sd_device, channels=channels, samplerate=self.samplerate,
                                         blocksize=BLOCK_SIZE, callback=self.audio_callback,
                                         latency='high', dtype='float32')
        except Exception as e:
            print("Failed to open stream with channels=", channels, ", trying mono fallback:", e)
            try:
                self.stream = sd.InputStream(device=sd_device, channels=1, samplerate=self.samplerate,
                                             blocksize=BLOCK_SIZE, callback=self.audio_callback,
                                             latency='high', dtype='float32')
            except Exception:
                raise

        # smoothing state
        self.smooth = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)

        # photo/slideshow state
        self.photo_folder = None
        self.photo_files = []
        self.photo_index = 0
        self.photo_enabled = False  # show slideshow in background of other modes
        self.photo_opacity = 0.8
        self.photo_interval = 3.0  # seconds between auto-advances
        # photo scaling: 'fit' -> KeepAspectRatio (letterbox), 'fill' -> KeepAspectRatioByExpanding (cover crop)
        self.photo_scale_mode = 'fit'
        # transition settings
        self.transition_mode = 'random'  # 'random', 'crossfade', 'zoom', 'slide', 'none'
        self.transition_duration = 600  # ms
        self.kick_threshold = 1.8  # multiplier over previous bass energy to count as a kick
        self.kick_cooldown = 0.3   # seconds between accepted kicks
        self.last_bass = 0.0
        self.last_kick_time = 0.0

        # setup UI: single main plot used for multiple visualizers
        # If QApplication wasn't created earlier, create it now
        if getattr(self, 'app', None) is None:
            try:
                self.app = QtWidgets.QApplication([])
            except Exception:
                self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.win = pg.GraphicsLayoutWidget(title="Audio Visualizer")
        self.win.resize(1000, 700)
        # allow background to show through the plotting widget
        try:
            self.win.setStyleSheet('background: transparent;')
        except Exception:
            pass

        self.plot = self.win.addPlot(row=0, col=0)
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.showGrid(x=False, y=True)
        # set default view ranges (time axis will be set at first update)
        self.plot.setYRange(-4.0, 4.0)
        self.plot.setXRange(-0.5, 0.0)
        # make plot background transparent so slideshow behind it is visible
        try:
            self.plot.setBackground(None)
        except Exception:
            try:
                self.plot.setBackground('transparent')
            except Exception:
                pass

        # curves (for waves mode) — we'll offset them vertically for stacked look
        self.curves = []
        # smaller offsets so stacked waves are centered and closer together
        self.curve_offsets = [-1.5, -0.5, 0.5, 1.5]
        # mode color defaults (hex strings)
        self.mode_colors = {
            'wave': ['#ff7f0e', '#2ca02c', '#1f77b4', '#d62728'],
            'bars': ['#ff7f0e', '#2ca02c', '#1f77b4', '#d62728'],
            'starburst': ['#ff7f0e', '#2ca02c', '#1f77b4'],  # bass, mid, treble
            'starfield': ['#ffffff']
        }
        for c in self.mode_colors['wave']:
            curve = self.plot.plot(pen=pg.mkPen(c, width=1.8))
            self.curves.append(curve)

        # bar items (for bars mode)
        x = np.array([0, 1, 2, 3], dtype=float)
        self.bar_item = pg.BarGraphItem(x=x, height=[0, 0, 0, 0], width=0.6,
                                       brushes=[pg.mkBrush(c) for c in self.mode_colors['bars']])
        self.plot.addItem(self.bar_item)

        # starburst items
        self.N_RAYS = 128
        self.RADIUS = 1.0
        self.ray_items = []
        for i in range(self.N_RAYS):
            item = pg.PlotDataItem(x=[0, 0], y=[0, 0], pen=pg.mkPen(color=(200, 200, 200, 120), width=2))
            self.plot.addItem(item)
            self.ray_items.append(item)

        # starfield (stars passing) items — use scatter for performance
        self.N_STARS = 200
        # star fields coordinates in normalized device space [-1,1]
        self.stars = np.empty((self.N_STARS, 3), dtype=float)  # x,y,z
        self._reset_stars()
        self.star_scatter = pg.ScatterPlotItem(size=2, brush=pg.mkBrush(255, 255, 255, 200))
        self.plot.addItem(self.star_scatter)

        # center glow (also used in some modes)
        self.center = pg.ScatterPlotItem([0], [0], size=20, brush=pg.mkBrush(255, 255, 255, 200))
        self.plot.addItem(self.center)

        # state
        self.time_x = None
        self.mode = 'wave'  # default mode
        # interactive parameters
        self.sensitivity = 1.0
        self.smooth_alpha = SMOOTH_ALPHA
        self.prev_heights = np.zeros(4, dtype=float)
        self.star_speed_mult = 1.0

        # keyboard shortcuts to switch modes (1..4)
        QtWidgets.QShortcut(QtGui.QKeySequence('1'), self.win, activated=lambda: self.set_mode('bars'))
        QtWidgets.QShortcut(QtGui.QKeySequence('2'), self.win, activated=lambda: self.set_mode('starburst'))
        QtWidgets.QShortcut(QtGui.QKeySequence('3'), self.win, activated=lambda: self.set_mode('wave'))
        QtWidgets.QShortcut(QtGui.QKeySequence('4'), self.win, activated=lambda: self.set_mode('starfield'))
        QtWidgets.QShortcut(QtGui.QKeySequence('5'), self.win, activated=lambda: self.set_mode('slideshow'))

        # timer
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(UPDATE_MS)

        # build control panel on the right
        self._build_control_panel()

        # helper: update which settings are visible based on current mode
        def _update_settings_visibility(mode):
            # hide all mode-specific groups first
            try:
                self.bars_settings.setVisible(False)
            except Exception:
                pass
            try:
                self.starburst_settings.setVisible(False)
            except Exception:
                pass
            try:
                self.wave_settings.setVisible(False)
            except Exception:
                pass
            try:
                self.starfield_settings.setVisible(False)
            except Exception:
                pass
            try:
                self.slideshow_settings.setVisible(False)
            except Exception:
                pass
            # show current
            if mode == 'bars':
                try:
                    self.bars_settings.setVisible(True)
                except Exception:
                    pass
            elif mode == 'starburst':
                try:
                    self.starburst_settings.setVisible(True)
                except Exception:
                    pass
            elif mode == 'wave':
                try:
                    self.wave_settings.setVisible(True)
                except Exception:
                    pass
            elif mode == 'starfield':
                try:
                    self.starfield_settings.setVisible(True)
                except Exception:
                    pass
            elif mode == 'slideshow':
                try:
                    self.slideshow_settings.setVisible(True)
                except Exception:
                    pass

        self._update_settings_visibility = _update_settings_visibility
        # ensure only current mode's settings are visible when the panel opens
        try:
            self._update_settings_visibility(self.mode)
        except Exception:
            pass

        # container: place plot and (hidden) controls side-by-side
        # Build a center stacked area which contains the visualization and an overlay for the Settings button
        self.container = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout()
        hl.setContentsMargins(6, 6, 6, 6)

        # Center area: visualization with an overlay for the Settings button
        center = QtWidgets.QWidget()
        center_layout = QtWidgets.QVBoxLayout()
        center_layout.setContentsMargins(0, 0, 0, 0)
        center.setLayout(center_layout)

        # Background labels for slideshow (two layers for cross-fade/transition)
        self.bg_label_back = QtWidgets.QLabel(center)
        self.bg_label_front = QtWidgets.QLabel(center)
        # We'll manage scaled pixmaps ourselves to preserve aspect ratio and letterbox
        for lbl in (self.bg_label_back, self.bg_label_front):
            lbl.setScaledContents(False)
            lbl.setAlignment(QtCore.Qt.AlignCenter)
            lbl.setVisible(False)
            lbl.setStyleSheet('background: black;')
            eff = QtWidgets.QGraphicsOpacityEffect()
            eff.setOpacity(1.0 if lbl is self.bg_label_back else 0.0)
            lbl.setGraphicsEffect(eff)
        # track which label is currently the 'back' (stable) label
        self._bg_front_is_first = False
        # The main visualization widget (added on top of the bg_label)
        center_layout.addWidget(self.win)

        # Overlay widget placed on top of the visualization. It will host the floating Settings button.
        overlay = QtWidgets.QWidget(center)
        overlay.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, False)
        overlay.setStyleSheet('background: transparent;')
        ov_layout = QtWidgets.QHBoxLayout()
        ov_layout.setContentsMargins(0, 0, 0, 0)
        ov_layout.addStretch(1)
        self.settings_button = QtWidgets.QPushButton('\u2699')
        self.settings_button.setToolTip('Show / hide settings panel (or press S)')
        self.settings_button.setFixedSize(36, 28)
        # simple flat circular-ish style
        self.settings_button.setStyleSheet('QPushButton { background: rgba(40,40,40,180); color: white; border-radius: 6px; }')
        self.settings_button.clicked.connect(lambda: self.control_widget.setVisible(not self.control_widget.isVisible()))
        ov_layout.addWidget(self.settings_button, 0, QtCore.Qt.AlignTop | QtCore.Qt.AlignRight)
        overlay.setLayout(ov_layout)
        overlay.setFixedSize(56, 44)
        overlay.move(max(8, center.width() - overlay.width() - 8), 8)

        # keep overlay positioned when center resizes
        try:
            orig_resize = center.resizeEvent
        except Exception:
            orig_resize = None

        def _on_center_resize(event, orig=orig_resize, ov=overlay, ctr=center):
            try:
                ov.move(max(8, ctr.width() - ov.width() - 8), 8)
                try:
                    self.bg_label_back.resize(ctr.width(), ctr.height())
                    self.bg_label_front.resize(ctr.width(), ctr.height())
                except Exception:
                    pass
            except Exception:
                pass
            if orig:
                try:
                    orig(event)
                except Exception:
                    pass
            # defensive re-assert of stacking order a short time after resize
            try:
                QtCore.QTimer.singleShot(50, self._reassert_stack)
            except Exception:
                pass

        center.resizeEvent = _on_center_resize

        hl.addWidget(center, stretch=1)

        # hide control widget by default (it will be shown as a separate right panel when toggled)
        self.control_widget.setVisible(False)
        hl.addWidget(self.control_widget, stretch=0)

        self.container.setLayout(hl)

        # Shortcut to toggle settings panel
        QtWidgets.QShortcut(QtGui.QKeySequence('S'), self.container, activated=lambda: self.control_widget.setVisible(not self.control_widget.isVisible()))

        # Photo slideshow timer (auto-advance)
        try:
            self.photo_timer = QtCore.QTimer()
            self.photo_timer.setInterval(int(self.photo_interval * 1000))
            self.photo_timer.timeout.connect(lambda: self._advance_photo())
            if self.photo_enabled or self.mode == 'slideshow':
                self.photo_timer.start()
        except Exception:
            # non-fatal
            pass

    def _reassert_stack(self):
        """Defensive: ensure bg_label is underneath the plotting widget.
        Some compositors or Qt backends can reorder children during repaint/resize; call this
        to re-lower the bg_label and raise the plotting widget.
        """
        try:
            # lower both background layers if present
            if hasattr(self, 'bg_label_back') and self.bg_label_back is not None:
                try:
                    self.bg_label_back.lower()
                except Exception:
                    pass
            if hasattr(self, 'bg_label_front') and self.bg_label_front is not None:
                try:
                    self.bg_label_front.lower()
                except Exception:
                    pass
            try:
                if hasattr(self, 'win') and self.win is not None:
                    self.win.raise_()
            except Exception:
                pass
        except Exception:
            pass

    def _start_transition(self, final_pix: QtGui.QPixmap):
        """Start a transition from the current back pixmap to final_pix using the selected transition mode."""
        try:
            # No transitions: immediate swap to final_pix (simple display)
            try:
                print(f"Applying photo immediately target_pix={final_pix.size()} front_first={self._bg_front_is_first}")
            except Exception:
                pass

            # choose back label to hold the stable image
            back = self.bg_label_back if not self._bg_front_is_first else self.bg_label_front
            front = self.bg_label_front if not self._bg_front_is_first else self.bg_label_back

            # set final pixmap on back, show it, hide other
            try:
                back.setPixmap(final_pix)
                back.setVisible(True)
                # ensure opacity effect
                be = back.graphicsEffect()
                if be is None:
                    be = QtWidgets.QGraphicsOpacityEffect()
                    back.setGraphicsEffect(be)
                be.setOpacity(self.photo_opacity)
            except Exception:
                pass

            try:
                front.setVisible(False)
                fe = front.graphicsEffect()
                if fe is None:
                    fe = QtWidgets.QGraphicsOpacityEffect()
                    front.setGraphicsEffect(fe)
                fe.setOpacity(0.0)
            except Exception:
                pass

            # ensure stacking order
            try:
                self._reassert_stack()
            except Exception:
                pass

            # keep back/front role unchanged (back remains back)
        except Exception as e:
            print('Apply photo failed:', e)

    def _reset_stars(self):
        # x,y in [-1,1], z in [0.2,1.0]
        self.stars[:, 0] = np.random.uniform(-1.0, 1.0, size=self.N_STARS)
        self.stars[:, 1] = np.random.uniform(-1.0, 1.0, size=self.N_STARS)
        self.stars[:, 2] = np.random.uniform(0.2, 1.0, size=self.N_STARS)

    def _set_rays(self, n):
        # remove existing ray items and recreate
        for it in self.ray_items:
            try:
                self.plot.removeItem(it)
            except Exception:
                pass
        self.ray_items = []
        self.N_RAYS = int(n)
        for i in range(self.N_RAYS):
            item = pg.PlotDataItem(x=[0, 0], y=[0, 0], pen=pg.mkPen(color=(200, 200, 200, 120), width=2))
            self.plot.addItem(item)
            self.ray_items.append(item)

    def _set_star_count(self, n):
        self.N_STARS = int(n)
        self.stars = np.empty((self.N_STARS, 3), dtype=float)
        self._reset_stars()

    # --- Slideshow helpers ---
    def _load_photo_files(self, folder):
        try:
            files = []
            for ext in ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.gif'):
                files.extend(glob.glob(os.path.join(folder, ext)))
            files = sorted(files)
            self.photo_files = files
            self.photo_folder = folder
            self.photo_index = 0
            if files:
                self._show_current_photo()
                print(f'Loaded {len(files)} photos from {folder}')
            else:
                print('No image files found in', folder)
        except Exception as e:
            print('Failed to load photo folder:', e)

    def _advance_photo(self, step=1):
        if not self.photo_files:
            return
        self.photo_index = (self.photo_index + step) % len(self.photo_files)
        self._show_current_photo()

    def _show_current_photo(self):
        if not self.photo_files:
            return
        path = self.photo_files[self.photo_index]
        try:
            pix = QtGui.QPixmap(path)
            if pix.isNull():
                print('Failed to load image', path)
                return
            # scale pixmap to bg_label size while preserving aspect ratio and letterbox
            w = max(2, self.bg_label_back.width())
            h = max(2, self.bg_label_back.height())
            # if sizes aren't ready, try to use parent/plot/container size as fallback
            if w <= 4 or h <= 4:
                try:
                    parent = self.bg_label_back.parentWidget()
                    pw = parent.width() if parent is not None else 0
                    ph = parent.height() if parent is not None else 0
                    if pw > 8 and ph > 8:
                        w = max(2, pw)
                        h = max(2, ph)
                    else:
                        # schedule a retry after layout settles
                        QtCore.QTimer.singleShot(120, lambda: self._show_current_photo())
                        return
                except Exception:
                    try:
                        QtCore.QTimer.singleShot(120, lambda: self._show_current_photo())
                    except Exception:
                        pass
                    return
            # Choose scaling behavior (fit=letterbox, fill=cover crop)
            final_pix = None
            try:
                if getattr(self, 'photo_scale_mode', 'fit') == 'fill':
                    # Fill/crop mode: scale pix to cover area (may crop edges) for a visually larger image
                    # Slight overscale (zoom) for a nicer look
                    zoom = 1.05
                    target_w = int(w * zoom)
                    target_h = int(h * zoom)
                    scaled = pix.scaled(target_w, target_h, QtCore.Qt.KeepAspectRatioByExpanding, QtCore.Qt.SmoothTransformation)
                    # crop center region of size w x h
                    sx = max(0, (scaled.width() - w) // 2)
                    sy = max(0, (scaled.height() - h) // 2)
                    final_pix = scaled.copy(sx, sy, w, h)
                else:
                    # Fit/contain mode: letterbox with black bars, preserve whole image
                    scaled = pix.scaled(w, h, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
                    target = QtGui.QPixmap(w, h)
                    target.fill(QtGui.QColor('black'))
                    painter = QtGui.QPainter(target)
                    x = (w - scaled.width()) // 2
                    y = (h - scaled.height()) // 2
                    painter.drawPixmap(x, y, scaled)
                    painter.end()
                    final_pix = target
            except Exception:
                # fallback: use the source pixmap scaled to available size without letterbox
                try:
                    final_pix = pix.scaled(w, h, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
                except Exception:
                    final_pix = pix
            # start transition to the new final pixmap
            try:
                # ensure stacking order before transition
                try:
                    self._reassert_stack()
                except Exception:
                    pass
                # set opacity on both layers according to configured photo_opacity
                for lbl in (self.bg_label_back, self.bg_label_front):
                    try:
                        eff = lbl.graphicsEffect()
                        if eff is None:
                            eff = QtWidgets.QGraphicsOpacityEffect()
                            lbl.setGraphicsEffect(eff)
                        eff.setOpacity(self.photo_opacity if lbl is self.bg_label_back else 0.0)
                    except Exception:
                        pass
                # perform animated transition (crossfade/slide/zoom/none)
                self._start_transition(final_pix)
            except Exception:
                pass
        except Exception as e:
            print('Error showing photo:', e)

    def _set_photo_enabled(self, enabled: bool):
        """Enable/disable automatic slideshow (background). Starts/stops the photo timer and updates bg visibility."""
        try:
            self.photo_enabled = bool(enabled)
            # show/hide background immediately
            try:
                self.bg_label_back.setVisible(self.photo_enabled or (self.mode == 'slideshow'))
                self.bg_label_front.setVisible(self.photo_enabled or (self.mode == 'slideshow'))
            except Exception:
                pass
            # ensure bg labels are behind the plotting widget when visible
            try:
                if (self.photo_enabled or (self.mode == 'slideshow')):
                    try:
                        self.bg_label_back.lower()
                    except Exception:
                        pass
                    try:
                        self.bg_label_front.lower()
                    except Exception:
                        pass
                    try:
                        self.win.raise_()
                    except Exception:
                        pass
            except Exception:
                pass
            if self.photo_enabled or self.mode == 'slideshow':
                try:
                    self.photo_timer.start()
                except Exception:
                    pass
            else:
                try:
                    self.photo_timer.stop()
                except Exception:
                    pass
        except Exception as e:
            print('Failed to set slideshow enabled:', e)

    def _build_control_panel(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)

        title = QtWidgets.QLabel('<b>Settings</b>')
        layout.addWidget(title)

        # Mode selector
        layout.addWidget(QtWidgets.QLabel('Mode'))
        mode_box = QtWidgets.QComboBox()
        mode_box.addItems(['bars', 'starburst', 'wave', 'starfield', 'slideshow'])
        mode_box.setCurrentText(self.mode)
        mode_box.currentTextChanged.connect(self.set_mode)
        layout.addWidget(mode_box)

        # Sensitivity
        layout.addWidget(QtWidgets.QLabel('Sensitivity'))
        sens_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        sens_slider.setRange(10, 500)
        sens_slider.setValue(int(self.sensitivity * 100))
        sens_slider.valueChanged.connect(lambda v: setattr(self, 'sensitivity', v / 100.0))
        layout.addWidget(sens_slider)

        # Smoothing
        layout.addWidget(QtWidgets.QLabel('Smoothing (EMA alpha)'))
        smooth_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        smooth_slider.setRange(0, 95)
        smooth_slider.setValue(int(self.smooth_alpha * 100))
        smooth_slider.valueChanged.connect(lambda v: setattr(self, 'smooth_alpha', v / 100.0))
        layout.addWidget(smooth_slider)

        # Ray count
        layout.addWidget(QtWidgets.QLabel('Starburst rays'))
        ray_spin = QtWidgets.QSpinBox()
        ray_spin.setRange(8, 512)
        ray_spin.setValue(self.N_RAYS)
        ray_spin.setSingleStep(8)
        ray_spin.valueChanged.connect(self._set_rays)
        layout.addWidget(ray_spin)

        # Star count
        layout.addWidget(QtWidgets.QLabel('Starfield stars'))
        star_spin = QtWidgets.QSpinBox()
        star_spin.setRange(10, 2000)
        star_spin.setValue(self.N_STARS)
        star_spin.setSingleStep(10)
        star_spin.valueChanged.connect(self._set_star_count)
        layout.addWidget(star_spin)

        # Star speed multiplier
        layout.addWidget(QtWidgets.QLabel('Star speed'))
        speed_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        speed_slider.setRange(0, 500)
        speed_slider.setValue(int(self.star_speed_mult * 100))
        speed_slider.valueChanged.connect(lambda v: setattr(self, 'star_speed_mult', v / 100.0))
        layout.addWidget(speed_slider)

        # Reset stars button
        reset_btn = QtWidgets.QPushButton('Reset stars')
        reset_btn.clicked.connect(self._reset_stars)
        layout.addWidget(reset_btn)

        # --- Slideshow / Photo settings (grouped) ---
        w_sl = QtWidgets.QWidget()
        sl_layout = QtWidgets.QVBoxLayout()
        sl_layout.setContentsMargins(0, 0, 0, 0)
        sl_layout.setSpacing(6)
        sl_layout.addWidget(QtWidgets.QLabel('<b>Slideshow / Photos</b>'))

        folder_row = QtWidgets.QWidget()
        fr_layout = QtWidgets.QHBoxLayout()
        fr_layout.setContentsMargins(0, 0, 0, 0)
        folder_row.setLayout(fr_layout)
        folder_edit = QtWidgets.QLineEdit()
        folder_btn = QtWidgets.QPushButton('Browse')
        def _browse_folder():
            d = QtWidgets.QFileDialog.getExistingDirectory(self.container, 'Select photo folder')
            if d:
                folder_edit.setText(d)
                self._load_photo_files(d)
        folder_btn.clicked.connect(_browse_folder)
        fr_layout.addWidget(folder_edit)
        fr_layout.addWidget(folder_btn)
        sl_layout.addWidget(folder_row)

        enable_cb = QtWidgets.QCheckBox('Enable slideshow background')
        enable_cb.setChecked(self.photo_enabled)
        enable_cb.stateChanged.connect(lambda s: self._set_photo_enabled(bool(s)))
        sl_layout.addWidget(enable_cb)

        sl_layout.addWidget(QtWidgets.QLabel('Slideshow opacity'))
        opacity_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        opacity_slider.setRange(0, 100)
        opacity_slider.setValue(int(self.photo_opacity * 100))
        opacity_slider.valueChanged.connect(lambda v: setattr(self, 'photo_opacity', v / 100.0))
        sl_layout.addWidget(opacity_slider)

        # Photo scale mode: fit (letterbox) or fill (cover/crop)
        sl_layout.addWidget(QtWidgets.QLabel('Photo scale'))
        scale_box = QtWidgets.QComboBox()
        scale_box.addItems(['fit', 'fill'])
        try:
            scale_box.setCurrentText(self.photo_scale_mode)
        except Exception:
            pass
        scale_box.currentTextChanged.connect(lambda t: setattr(self, 'photo_scale_mode', t))
        sl_layout.addWidget(scale_box)

        # Slideshow interval control (seconds)
        sl_layout.addWidget(QtWidgets.QLabel('Slideshow interval (s)'))
        interval_spin = QtWidgets.QDoubleSpinBox()
        interval_spin.setRange(0.5, 60.0)
        interval_spin.setSingleStep(0.5)
        interval_spin.setValue(float(self.photo_interval))
        def _set_interval(v):
            try:
                self.photo_interval = float(v)
            except Exception:
                self.photo_interval = v
            try:
                if hasattr(self, 'photo_timer') and self.photo_timer is not None:
                    self.photo_timer.setInterval(int(self.photo_interval * 1000))
            except Exception:
                pass
        interval_spin.valueChanged.connect(_set_interval)
        sl_layout.addWidget(interval_spin)

        # Transition chooser
        sl_layout.addWidget(QtWidgets.QLabel('Photo transition'))
        trans_box = QtWidgets.QComboBox()
        trans_box.addItems(['random', 'crossfade', 'zoom', 'slide', 'none'])
        trans_box.setCurrentText(self.transition_mode)
        trans_box.currentTextChanged.connect(lambda t: setattr(self, 'transition_mode', t))
        sl_layout.addWidget(trans_box)

        sl_layout.addWidget(QtWidgets.QLabel('Transition duration (ms)'))
        trans_dur = QtWidgets.QSpinBox()
        trans_dur.setRange(100, 5000)
        trans_dur.setSingleStep(100)
        trans_dur.setValue(int(self.transition_duration))
        trans_dur.valueChanged.connect(lambda v: setattr(self, 'transition_duration', int(v)))
        sl_layout.addWidget(trans_dur)

        sl_layout.addWidget(QtWidgets.QLabel('Kick sensitivity (higher = fewer advances)'))
        kick_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        kick_slider.setRange(110, 400)
        kick_slider.setValue(int(self.kick_threshold * 100))
        kick_slider.valueChanged.connect(lambda v: setattr(self, 'kick_threshold', v / 100.0))
        sl_layout.addWidget(kick_slider)

        next_btn = QtWidgets.QPushButton('Next photo (manual)')
        next_btn.clicked.connect(lambda: self._advance_photo())
        sl_layout.addWidget(next_btn)

        w_sl.setLayout(sl_layout)
        w_sl.setVisible(False)
        layout.addWidget(w_sl)
        self.slideshow_settings = w_sl

        layout.addStretch(1)
        w.setLayout(layout)
        self.control_widget = w

        # --- mode-specific settings groups ---
        # helpers for colors
        def _hex_to_rgb(hexstr):
            h = hexstr.lstrip('#')
            if len(h) == 3:
                h = ''.join([c*2 for c in h])
            r = int(h[0:2], 16)
            g = int(h[2:4], 16)
            b = int(h[4:6], 16)
            return (r, g, b)

        def _make_color_button(initial_hex, on_change):
            btn = QtWidgets.QPushButton()
            btn.setFixedSize(80, 22)
            def _apply_color(hexcol):
                btn.setStyleSheet(f'background: {hexcol}; border: 1px solid #333;')
            _apply_color(initial_hex)
            def _pick():
                # use QColorDialog from QtWidgets (QtGui may not expose QColorDialog in some bindings)
                col = QtWidgets.QColorDialog.getColor(QtGui.QColor(initial_hex), self.container)
                if col.isValid():
                    hexn = col.name()
                    _apply_color(hexn)
                    on_change(hexn)
            btn.clicked.connect(_pick)
            return btn

        # Bars settings (colors for each bar)
        bars_w = QtWidgets.QWidget()
        bars_l = QtWidgets.QFormLayout()
        bars_w.setLayout(bars_l)
        bars_l.addRow(QtWidgets.QLabel('<b>Bars colors</b>'))
        self.bars_color_buttons = []
        for i, label in enumerate(['Bass', 'Mid', 'Treble', 'Volume']):
            init = self.mode_colors['bars'][i]
            def _make_onchange(idx):
                return lambda hexn: (self.mode_colors['bars'].__setitem__(idx, hexn), self.bar_item.setOpts(brushes=[pg.mkBrush(c) for c in self.mode_colors['bars']]))
            btn = _make_color_button(init, _make_onchange(i))
            self.bars_color_buttons.append(btn)
            bars_l.addRow(label, btn)
        bars_w.setVisible(False)
        layout.addWidget(bars_w)
        self.bars_settings = bars_w

        # Starburst settings (colors for bands)
        sb_w = QtWidgets.QWidget()
        sb_l = QtWidgets.QFormLayout()
        sb_w.setLayout(sb_l)
        sb_l.addRow(QtWidgets.QLabel('<b>Starburst colors</b>'))
        self.sb_color_buttons = []
        for i, label in enumerate(['Bass color', 'Mid color', 'Treble color']):
            init = self.mode_colors['starburst'][i]
            def _make_onchange_sb(idx):
                return lambda hexn: self.mode_colors['starburst'].__setitem__(idx, hexn)
            btn = _make_color_button(init, _make_onchange_sb(i))
            self.sb_color_buttons.append(btn)
            sb_l.addRow(label, btn)
        sb_w.setVisible(False)
        layout.addWidget(sb_w)
        self.starburst_settings = sb_w

        # Wave settings (curve colors)
        wave_w = QtWidgets.QWidget()
        wave_l = QtWidgets.QFormLayout()
        wave_w.setLayout(wave_l)
        wave_l.addRow(QtWidgets.QLabel('<b>Wave colors</b>'))
        self.wave_color_buttons = []
        for i, label in enumerate(['Bass wave', 'Mid wave', 'Treble wave', 'Overall']):
            init = self.mode_colors['wave'][i]
            def _make_onchange_wave(idx):
                return lambda hexn: (self.mode_colors['wave'].__setitem__(idx, hexn), self.curves[idx].setPen(pg.mkPen(hexn, width=1.8)))
            btn = _make_color_button(init, _make_onchange_wave(i))
            self.wave_color_buttons.append(btn)
            wave_l.addRow(label, btn)
        wave_w.setVisible(False)
        layout.addWidget(wave_w)
        self.wave_settings = wave_w

        # Starfield settings (star color)
        sf_w = QtWidgets.QWidget()
        sf_l = QtWidgets.QFormLayout()
        sf_w.setLayout(sf_l)
        sf_l.addRow(QtWidgets.QLabel('<b>Starfield color</b>'))
        init = self.mode_colors['starfield'][0]
        def _on_sf(hexn):
            self.mode_colors['starfield'][0] = hexn
        sf_btn = _make_color_button(init, _on_sf)
        sf_w.setVisible(False)
        sf_l.addRow('Star color', sf_btn)
        layout.addWidget(sf_w)
        self.starfield_settings = sf_w

    # keyboard handled via Qt Shortcuts (see __init__)

    def set_mode(self, mode):
        valid = ('bars', 'starburst', 'wave', 'starfield', 'slideshow')
        if mode not in valid:
            print('Unknown mode', mode)
            return
        # clear/hide all visual items first to avoid artifacts
        for curve in self.curves:
            try:
                curve.clear()
            except Exception:
                pass
        try:
            self.bar_item.setVisible(False)
        except Exception:
            pass
        for it in self.ray_items:
            try:
                it.setVisible(False)
                it.setData(x=[], y=[])
            except Exception:
                pass
        try:
            self.star_scatter.setVisible(False)
            self.star_scatter.setData([])
        except Exception:
            pass
        try:
            self.center.setVisible(False)
        except Exception:
            pass

        # ensure the plotting widget is visible by default (slideshow mode will hide it)
        try:
            self.win.setVisible(True)
        except Exception:
            pass

        # ensure bg_label stays behind the plotting widget when plot is shown
        try:
            if hasattr(self, 'bg_label_back'):
                try:
                    self.bg_label_back.lower()
                except Exception:
                    pass
            if hasattr(self, 'bg_label_front'):
                try:
                    self.bg_label_front.lower()
                except Exception:
                    pass
            try:
                self.win.raise_()
            except Exception:
                pass
        except Exception:
            pass

        # now configure view per mode
        if mode == 'wave':
            # time-domain stacked waves
            self.plot.setYRange(-4.0, 4.0)
            self.plot.setXRange(-0.5, 0.0)
            for c in self.curves:
                c.setData([], [])
            self.bar_item.setVisible(False)
        elif mode == 'bars':
            # show bars; use categorical X range
            self.plot.setXRange(-0.5, 3.5)
            self.plot.setYRange(0, 4)
            # clear curves
            for c in self.curves:
                c.clear()
            self.bar_item.setVisible(True)
        elif mode == 'starburst':
            # square view for radial burst
            self.plot.setXRange(-1.2, 1.2)
            self.plot.setYRange(-1.2, 1.2)
            for it in self.ray_items:
                it.setVisible(True)
        elif mode == 'starfield':
            # wide view for starfield
            self.plot.setXRange(-2.0, 2.0)
            self.plot.setYRange(-2.0, 2.0)
            self.star_scatter.setVisible(True)
        elif mode == 'slideshow':
            # show only the slideshow image
            try:
                # hide plotting widget to reveal the background label
                self.win.setVisible(False)
            except Exception:
                pass
            try:
                # show the background if photos loaded
                if self.photo_files:
                    try:
                        self.bg_label_back.setVisible(True)
                        self.bg_label_front.setVisible(True)
                    except Exception:
                        pass
                    self._show_current_photo()
                    # ensure timer is running while in slideshow
                    try:
                        self._set_photo_enabled(True)
                    except Exception:
                        pass
            except Exception:
                pass

        self.mode = mode
        print('Switched mode ->', mode)
        # update which settings are visible in the control panel
        try:
            self._update_settings_visibility(mode)
        except Exception:
            pass
        # ensure background visibility follows the photo_enabled flag when not in slideshow
        try:
            if mode != 'slideshow':
                try:
                    self.bg_label_back.setVisible(self.photo_enabled)
                    self.bg_label_front.setVisible(self.photo_enabled)
                except Exception:
                    pass
                # ensure background labels are underneath the plotting widget
                try:
                    if self.photo_enabled:
                        try:
                            self.bg_label_back.lower()
                        except Exception:
                            pass
                        try:
                            self.bg_label_front.lower()
                        except Exception:
                            pass
                        try:
                            self.win.raise_()
                        except Exception:
                            pass
                except Exception:
                    pass
        except Exception:
            pass

        # schedule a defensive re-assert shortly after switching modes
        try:
            QtCore.QTimer.singleShot(50, self._reassert_stack)
        except Exception:
            pass

    def audio_callback(self, indata, frames, time, status):
        if status:
            print(status, file=sys.stderr)
        # indata shape: (frames, channels)
        self.audio_buffer.add(indata.copy())

    def start(self):
        try:
            self.stream.start()
        except Exception as e:
            print("Failed to open input stream:", e)
            raise
        # show combined container (plot + controls) if available
        try:
            self.container.show()
        except Exception:
            self.win.show()
        sys.exit(self.app.exec_())

    def update(self):
        n = N_FFT
        data = self.audio_buffer.get_recent(n)
        # apply window
        window = np.hanning(n)
        data_win = data * window

        # RMS volume (short-term)
        rms = math.sqrt(np.mean(data_win ** 2))

        # FFT
        fft = np.fft.rfft(data_win)
        mag = np.abs(fft)
        freqs = np.fft.rfftfreq(n, 1.0 / self.samplerate)
        # simple kick detection (based on bass band energy) to advance slideshow
        try:
            current_bass = band_energy(mag, freqs, *BASS_RANGE)
            now = time.time()
            if self.photo_files and (self.photo_enabled or self.mode == 'slideshow'):
                if current_bass > (self.last_bass * self.kick_threshold) and (now - self.last_kick_time) > self.kick_cooldown and current_bass > 1e-8:
                    self._advance_photo()
                    self.last_kick_time = now
                # ensure bg visibility when enabled or in slideshow mode
                try:
                    if self.mode != 'slideshow':
                        try:
                            self.bg_label_back.setVisible(self.photo_enabled)
                            self.bg_label_front.setVisible(self.photo_enabled)
                        except Exception:
                            pass
                    else:
                        try:
                            self.bg_label_back.setVisible(True)
                            self.bg_label_front.setVisible(True)
                        except Exception:
                            pass
                except Exception:
                    pass
            self.last_bass = 0.9 * self.last_bass + 0.1 * current_bass
        except Exception:
            # non-fatal if kick logic fails
            pass
        # dispatch by mode
        if self.time_x is None or self.time_x.size != n:
            # center the time axis around 0 and span N_FFT samples
            span = float(n) / float(self.samplerate)
            self.time_x = np.linspace(-span / 2.0, span / 2.0, n)

        def band_wave(fft_vals, freqs, low, high):
            mask = (freqs >= low) & (freqs < high)
            b_fft = np.zeros_like(fft_vals)
            if np.any(mask):
                b_fft[mask] = fft_vals[mask]
            wave = np.fft.irfft(b_fft, n)
            m = np.max(np.abs(wave)) + 1e-12
            return wave / m

        if self.mode == 'wave':
            bass_w = band_wave(fft, freqs, *BASS_RANGE)
            mid_wv = band_wave(fft, freqs, *MID_RANGE)
            treble_wv = band_wave(fft, freqs, *TREBLE_RANGE)
            overall = data_win / (np.max(np.abs(data_win)) + 1e-12)
            waves = [bass_w, mid_wv, treble_wv, overall]
            # ensure the plot X range matches the centered time axis so waves are visible
            try:
                self.plot.setXRange(self.time_x[0], self.time_x[-1])
            except Exception:
                pass
            # decimate plotted points if FFT size is large to keep rendering smooth
            decimation = max(1, int(n // 2048))
            tx = self.time_x[::decimation]
            # apply sensitivity and center/stretch waves across the x axis
            # ensure curve colors reflect current settings
            for idx, curve in enumerate(self.curves):
                try:
                    curve.setPen(pg.mkPen(self.mode_colors['wave'][idx], width=1.8))
                except Exception:
                    pass
            for curve, w, off in zip(self.curves, waves, self.curve_offsets):
                try:
                    # decimate the wave samples for plotting
                    curve.setData(tx, (w[::decimation] * self.sensitivity * 0.9) + off)
                except Exception:
                    # fallback to full data if decimated assignment fails
                    curve.setData(self.time_x, (w * self.sensitivity * 0.9) + off)
            # hide other items
            self.bar_item.setVisible(False)
            for it in self.ray_items:
                it.setVisible(False)
            self.star_scatter.setVisible(False)
            self.center.setVisible(False)

        elif self.mode == 'bars':
            # compute band energies and volume
            b = band_energy(mag, freqs, *BASS_RANGE)
            mval = band_energy(mag, freqs, *MID_RANGE)
            tval = band_energy(mag, freqs, *TREBLE_RANGE)
            v = math.sqrt(np.mean(data_win ** 2))
            # to dB
            def to_db(x):
                return 20.0 * math.log10(x + 1e-8)
            vals_db = np.array([to_db(b), to_db(mval), to_db(tval), to_db(v)])
            def norm_db(x, min_db=-80, max_db=-10):
                return np.clip((x - min_db) / (max_db - min_db), 0.0, 1.0)
            heights = np.array([norm_db(v) for v in vals_db], dtype=float)
            # apply sensitivity and scale for visibility
            heights_scaled = heights * 3.0 * self.sensitivity
            # smoothing (EMA) across frames
            self.prev_heights = self.smooth_alpha * heights_scaled + (1.0 - self.smooth_alpha) * self.prev_heights
            self.bar_item.setOpts(height=list(self.prev_heights), brushes=[pg.mkBrush(c) for c in self.mode_colors['bars']])
            self.bar_item.setVisible(True)
            for it in self.ray_items:
                it.setVisible(False)
            self.star_scatter.setVisible(False)
            self.center.setVisible(True)
            self.center.setSize(10 + heights[3] * 60)

        elif self.mode == 'starburst':
            spec = mag
            spec_norm = spec / (np.max(spec) + 1e-12)
            L = 1.0 * self.sensitivity
            for i, item in enumerate(self.ray_items):
                idx = int(i / self.N_RAYS * spec_norm.size)
                val = float(spec_norm[idx])
                length = (val ** 0.6) * L
                theta = 2.0 * math.pi * i / self.N_RAYS
                x2 = math.cos(theta) * length
                y2 = math.sin(theta) * length
                item.setData(x=[0, x2], y=[0, y2])
                f = freqs[idx] if idx < freqs.size else freqs[-1]
                # pick base color depending on band
                try:
                    if f <= BASS_RANGE[1]:
                        base_hex = self.mode_colors['starburst'][0]
                    elif f <= MID_RANGE[1]:
                        base_hex = self.mode_colors['starburst'][1]
                    else:
                        base_hex = self.mode_colors['starburst'][2]
                    br, bg, bb = tuple(int(base_hex.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
                except Exception:
                    br, bg, bb = (200, 150, 100)
                # scale color intensity by value and add a bit from rms
                scale = 0.25 + 0.75 * (val ** 0.9)
                r = int(max(0, min(255, br * scale + (rms * 50))))
                g = int(max(0, min(255, bg * scale + (rms * 30))))
                bcol = int(max(0, min(255, bb * scale + (rms * 10))))
                a = int(max(60, min(255, 120 * (0.4 + 0.6 * val))))
                pen = pg.mkPen(color=(r, g, bcol, a), width=2)
                item.setPen(pen)
                item.setVisible(True)
            self.bar_item.setVisible(False)
            self.star_scatter.setVisible(False)
            self.center.setVisible(True)
            self.center.setSize(8 + np.clip(rms * 50.0, 0.0, 1.0) * 60)

        elif self.mode == 'starfield':
            # move stars toward viewer; speed scales with volume
            vol = np.clip(rms * 100.0, 0.0, 5.0) * self.star_speed_mult * self.sensitivity
            # decrease z by speed; if behind viewer (z<=0), reset
            self.stars[:, 2] -= 0.02 + vol * 0.02
            reset_idx = self.stars[:, 2] <= 0.05
            if np.any(reset_idx):
                self.stars[reset_idx, 0] = np.random.uniform(-1.0, 1.0, size=reset_idx.sum())
                self.stars[reset_idx, 1] = np.random.uniform(-1.0, 1.0, size=reset_idx.sum())
                self.stars[reset_idx, 2] = np.random.uniform(0.5, 1.0, size=reset_idx.sum())

            # project to screen coords: simple perspective x/z, y/z
            sx = self.stars[:, 0] / self.stars[:, 2]
            sy = self.stars[:, 1] / self.stars[:, 2]
            # filter ones inside view
            mask = (np.abs(sx) < 2.0) & (np.abs(sy) < 2.0)
            sizes = (1.5 / (self.stars[:, 2] + 1e-6)) * (1.0 + vol)
            # star color from settings
            try:
                s_hex = self.mode_colors['starfield'][0]
                sr, sg, sb = tuple(int(s_hex.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
            except Exception:
                sr, sg, sb = (255, 255, 255)
            spots = []
            for i in range(self.N_STARS):
                if not mask[i]:
                    continue
                alpha = int(max(30, min(255, 120 + (1.0 - self.stars[i, 2]) * 135)))
                spots.append({'pos': (sx[i], sy[i]), 'size': max(1, min(12, sizes[i])), 'brush': pg.mkBrush(sr, sg, sb, alpha)})
            self.star_scatter.setData(spots)
            self.star_scatter.setVisible(True)
            self.bar_item.setVisible(False)
            for it in self.ray_items:
                it.setVisible(False)
            self.center.setVisible(False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Real-time audio visualizer')
    parser.add_argument('--list-devices', action='store_true', help='List available audio devices and exit')
    parser.add_argument('--device-index', type=int, help='Select device by index')
    parser.add_argument('--device-name', type=str, help='Select device by (partial) name')
    parser.add_argument('--diagnose', action='store_true', help='Show PortAudio installation hints')
    parser.add_argument('--mode', type=str, choices=['bars', 'starburst', 'wave', 'starfield', 'slideshow'], help='Choose initial visualizer mode')
    parser.add_argument('--photo-folder', type=str, help='Start with a photo folder for slideshow (optional)')
    args = parser.parse_args()

    if args.diagnose:
        diagnose_portaudio()
        sys.exit(0)

    if args.list_devices:
        try:
            devs = sd.query_devices()
            for i, d in enumerate(devs):
                print(f"[{i}] {d['name']}  (in:{d.get('max_input_channels',0)} out:{d.get('max_output_channels',0)})")
        except Exception as e:
            print('Failed to query devices:', e)
            print('You may need to install PortAudio (see --diagnose)')
        sys.exit(0)

    # choose device preference
    device = None
    if args.device_index is not None:
        device = args.device_index
    elif args.device_name:
        device = args.device_name

    app = VisualizerApp(device=device)
    if args.mode:
        app.set_mode(args.mode)
    if args.photo_folder:
        app._load_photo_files(args.photo_folder)
        app.photo_enabled = True
    app.start()
