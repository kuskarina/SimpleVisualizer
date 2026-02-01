# Audio Visualizer (Python + pyqtgraph)

This project is a small real-time audio visualizer written in Python using `sounddevice`, `numpy`, and `pyqtgraph`.

It supports multiple visualizer modes (switchable at runtime):
- bars — classic vertical bars for Bass / Mid / Treble / Volume
- starburst — radial rays mapped to the FFT spectrum
- wave — stacked band-limited time-domain waveforms (Bass / Mid / Treble / Overall)
- starfield — stars flying past (cockpit view) whose speed/size scale with volume

Requirements
- Python 3.8+
- See `requirements.txt` for Python packages: `sounddevice`, `numpy`, `pyqtgraph`, `PyQt5`.

Important system dependencies (Linux)
- PortAudio (native library) — required by `sounddevice`:
	- Debian/Ubuntu: `sudo apt install -y libportaudio2 portaudio19-dev build-essential python3-dev`
	- Fedora: `sudo dnf install -y portaudio portaudio-devel @development-tools python3-devel`
	- Arch: `sudo pacman -Syu portaudio`
- Qt XCB/Wayland helper libs — required to run PyQt5 GUI on many Linux desktops:
	- Debian/Ubuntu example (common missing pieces):
		```bash
		sudo apt update
		sudo apt install -y libxcb-xinerama0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 \
			libxcb-keysyms1 libxcb-randr0 libxcb-util1 libxcb-xfixes0 libxcb-shm0 libxcb-sync1 \
			libxcb1 libx11-xcb1 libgl1-mesa-glx libglu1-mesa qtwayland5 xwayland
		```

Quick start (recommended using a venv)

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install Python dependencies:

```bash
pip install -r requirements.txt
```

3. Run the visualizer (default mode = wave):

```bash
python visualizer.py
```

Conda alternative (easiest on Linux if you hit system library problems):

```bash
conda create -n audio python=3.12 -y
conda activate audio
conda install -c conda-forge python-sounddevice numpy pyqt pyqtgraph -y
python visualizer.py
```

Usage and controls
- Command-line options:
	- `--list-devices` — print available audio devices (index, name, in/out channels) and exit.
	- `--device-index N` — choose a device by index.
	- `--device-name NAME` — choose a device by a partial name match.
	- `--mode <bars|starburst|wave|starfield>` — start in a specific visualizer mode.
	- `--diagnose` — print PortAudio install hints for your OS.

- Keyboard shortcuts (when the GUI has focus):
	- `1` → bars
	- `2` → starburst
	- `3` → wave
	- `4` → starfield

Notes on device selection
- To capture system playback ("what you hear") on Linux look for devices whose name contains `monitor` (PulseAudio/pipewire monitor of a sink). Use `--list-devices` and pass `--device-name monitor` or `--device-index <N>`.
- If a chosen device supports fewer channels than requested the script will fall back to mono automatically and try to pick a suitable input/monitor device.

Common problems & troubleshooting

- Error: "PortAudio library not found"
	- Cause: the native PortAudio library is not installed on your system. Fix by installing the PortAudio packages for your distro (see "Important system dependencies" above) and then reinstall `sounddevice` inside your venv:
		# Audio Visualizer (Python + pyqtgraph)

		This project is a small real-time audio visualizer written in Python using `sounddevice`, `numpy`, and `pyqtgraph`.

		It supports multiple visualizer modes (switchable at runtime):
		- bars — classic vertical bars for Bass / Mid / Treble / Volume
		- starburst — radial rays mapped to the FFT spectrum
		- wave — stacked band-limited time-domain waveforms (Bass / Mid / Treble / Overall)
		- starfield — stars flying past (cockpit view) whose speed/size scale with volume

		Requirements
		- Python 3.8+
		- See `requirements.txt` for Python packages: `sounddevice`, `numpy`, `pyqtgraph`, `PyQt5`.

		Important system dependencies (Linux)
		- PortAudio (native library) — required by `sounddevice`:
			- Debian/Ubuntu: `sudo apt install -y libportaudio2 portaudio19-dev build-essential python3-dev`
			- Fedora: `sudo dnf install -y portaudio portaudio-devel @development-tools python3-devel`
			- Arch: `sudo pacman -Syu portaudio`
		- Qt XCB/Wayland helper libs — required to run PyQt5 GUI on many Linux desktops:
			- Debian/Ubuntu example (common missing pieces):
				```bash
				sudo apt update
				sudo apt install -y libxcb-xinerama0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 \
					libxcb-keysyms1 libxcb-randr0 libxcb-util1 libxcb-xfixes0 libxcb-shm0 libxcb-sync1 \
					libxcb1 libx11-xcb1 libgl1-mesa-glx libglu1-mesa qtwayland5 xwayland
				```

		Quick start (recommended using a venv)

		1. Create and activate a virtual environment:

		```bash
		python -m venv .venv
		source .venv/bin/activate
		```

		2. Install Python dependencies:

		```bash
		pip install -r requirements.txt
		```

		3. Run the visualizer (default mode = wave):

		```bash
		python visualizer.py
		```

		Conda alternative (easiest on Linux if you hit system library problems):

		```bash
		conda create -n audio python=3.12 -y
		conda activate audio
		conda install -c conda-forge python-sounddevice numpy pyqt pyqtgraph -y
		python visualizer.py
		```

		Usage and controls
		- Command-line options (see also `python visualizer.py --help`):
			- `--list-devices` — print available audio devices (index, name, in/out channels) and exit.
			- `--device-index N` — choose a device by index.
			- `--device-name NAME` — choose a device by a partial name match.
			- `--mode <bars|starburst|wave|starfield|slideshow>` — start in a specific visualizer mode.
			- `--photo-folder PATH` — load images from PATH at startup and enable the slideshow background.
			- `--diagnose` — print PortAudio install hints for your OS.

		- Keyboard shortcuts (when the GUI has focus):
			- `1` → bars
			- `2` → starburst
			- `3` → wave
			- `4` → starfield

		Notes on device selection
		- To capture system playback ("what you hear") on Linux look for devices whose name contains `monitor` (PulseAudio/pipewire monitor of a sink). Use `--list-devices` and pass `--device-name monitor` or `--device-index <N>`.
		- If a chosen device supports fewer channels than requested the script will fall back to mono automatically and try to pick a suitable input/monitor device.

		Common problems & troubleshooting

		- Error: "PortAudio library not found"
			- Cause: the native PortAudio library is not installed on your system. Fix by installing the PortAudio packages for your distro (see "Important system dependencies" above) and then reinstall `sounddevice` inside your venv:
				```bash
				pip uninstall -y sounddevice
				pip install sounddevice
				```

		- Error: "Invalid number of channels" / PaErrorCode -9998
			- Cause: the selected device does not support the number of input channels requested (e.g., device is output-only or mono). Use `--list-devices` to pick a different device (monitor or input). The script will attempt a mono fallback automatically.

		- Error: "Could not load the Qt platform plugin 'xcb'"
			- Cause: missing system X11/XCB helper libraries or mismatch between PyQt5 and system Qt. On Debian/Ubuntu install the common missing packages shown above. Alternatively use the `conda` route which bundles Qt and PyQt.
			- Debugging: run with plugin debug to see missing symbols:
				```bash
				export QT_DEBUG_PLUGINS=1
				python visualizer.py --list-devices
				```

		- Wayland: if you use GNOME on Wayland, you may see a warning about XWayland. You can try running with the Wayland backend:
			```bash
			export QT_QPA_PLATFORM=wayland
			python visualizer.py
			```
			Or install `qtwayland5` / `qt5-wayland` for Wayland support.

		Tips & tuning
		- Tweak these constants in `visualizer.py` for responsiveness and load:
			- `BLOCK_SIZE` — audio buffer size (smaller = lower latency but more CPU callbacks)
			- `N_FFT` — FFT size (larger = better frequency resolution, more CPU)
			- `UPDATE_MS` — UI refresh interval in ms (lower = smoother visuals but more CPU)
		- If you want to visualize system playback and don't see a monitor device in `--list-devices` you may need to enable a monitor/loopback sink in PulseAudio or PipeWire; tell me which audio server you use and I can give exact commands.

		Next steps / suggestions
		- Add an on-screen settings panel (sensitivity, smoothing, FFT size, number of stars/rays)
		- Export frames or record a short video of the visualization
		- Add presets for color schemes or reactive animations

		## Known issues & current status

		This project is actively being developed; here are a few issues you may encounter and the current workarounds or status:

		- Photos sometimes appeared very small or not visible immediately after a refactor.
			- Status: fixed — the loader now retries if the widget sizes aren't available and falls back to the parent/container size so images are created at a sensible resolution.

		- Transitions were complex and caused ordering/visibility bugs on some setups.
			- Status: simplified — multi-mode transitions were removed and replaced with a simple immediate apply (no animation) to keep behavior reliable. If you'd rather have a fade, I can restore a simple fade option.

		- Photo scaling looked wrong for many users (images either tiny with big letterbox bars, or aggressively cropped).
			- Status: configurable — there's now a slideshow setting `Photo scale` (in Settings → Slideshow / Photos) with two options:
				- `fit` — Keep the whole image visible and center it with letterbox bars if needed (recommended for portraits and normal display).
				- `fill` — Scale to cover the area and center-crop (good when you want full-bleed backgrounds).

		- Z-order / stacking issues on Wayland or certain compositors: some Qt backends may reorder child widgets causing the background to appear above the visualization.
			- Status: mitigated — the code defensively calls `.lower()` on background labels and `.raise_()` on the plot widget; this usually works but may still behave differently under some compositors. Workaround: toggle the settings panel or resize the window once; if it happens repeatedly I can implement a more robust stacking layout.

		- Debug output: the app prints short messages when loading and applying images (e.g., `Showing photo: ...` and `Applying photo immediately ...`). If you report problems, include these console lines — they show whether the image was loaded and what size was used.

		- Remaining polish items (optional enhancements):
			- Add an on-screen overlay showing the current photo filename and index (useful when debugging slideshow behavior).
			- Add an automatic scaling rule (e.g., `fit` for portrait, `fill` for landscape) — I can implement this quickly if you want it.
			- Remove the now-unused transition dropdown from the Settings UI to avoid confusion.

		If you hit any errors, paste the exact traceback and I’ll help diagnose the cause (device names, distro info and the output of `python visualizer.py --list-devices` are especially helpful).

