# SC Analysis

<img src="sc_analysis/resources/icon_256.png" alt="SC Analysis icon" width="96" align="right">

Desktop app for analysing Neuropixels recordings from the mouse superior colliculus
(SC). It turns the `SC_analysis_v24.ipynb` pipeline into a GUI: a read-only trace viewer
for the concatenated, Kilosort-sorted recording, plus every analysis from the notebook
(stimulus sync, receptive-field mapping, Baden-style functional clustering, peak pickers,
sweep / loom / CCF / pupil analyses) and classification pooled across many recordings,
run from buttons instead of cells. It reads both the older SpikeGLX + PsychoPy recordings and
the new VisRig + Open Ephys recordings (including LiveRF's recorded battery).

## Screenshots

![The read-only trace viewer: the concatenated recording coloured by shank, sorted units on their best channels and stimulus onsets.](docs/screenshots/01-recording-viewer.jpg)
![Receptive fields mapped from sparse noise, plotted against recording depth with example single-unit STAs.](docs/screenshots/02-rf-maps.jpg)
![The Baden browser shows one unit's chirp, step, RF-aligned moving bar and colour responses.](docs/screenshots/03-baden-browser.jpg)
![The LiveRF battery: one unit's rasters and PSTHs for its target's preferred and opposite stimuli.](docs/screenshots/04-liverf-battery.jpg)
![Anticipation: spikes aligned to the moment the moving bar reaches the RF edge; this unit responds before the bar arrives.](docs/screenshots/05-anticipation.jpg)
![Functional clusters from SparsePCA + GMM, pooled across several recordings.](docs/screenshots/06-pooled-classification.jpg)
![Pupil detection on an eye video: the detected pupil on frames through the video and its position over time.](docs/screenshots/07-pupil-detection.jpg)

*Screenshots use the synthetic demo recordings built into the app's self-test.*

## Download and install

Get the installer for your computer from the
[latest release](https://github.com/jerjely/SC-Analysis/releases/latest):

| Computer | File | Notes |
|---|---|---|
| Windows 10/11 (64-bit) | `SC-Analysis-<version>-Windows-setup.exe` | Installs for your user only, no admin rights. Adds a Start menu entry and an optional desktop shortcut. |
| Mac with Apple silicon (M1–M4) | `SC-Analysis-<version>-macOS-AppleSilicon.pkg` | Installs **SC Analysis** into /Applications. |
| Mac with Intel processor | `SC-Analysis-<version>-macOS-Intel.pkg` | Installs **SC Analysis** into /Applications (also runs on Apple silicon via Rosetta). |

The installers are not code-signed, so you'll see a warning the first time:

* **Windows:** "Windows protected your PC" → **More info → Run anyway**.
* **Mac:** if the package is blocked, open **System Settings → Privacy & Security**, scroll
  down and click **Open Anyway** (or right-click the .pkg → **Open**).

**Help → About** shows the installed version.

### What is not included

The app reads the *output* of these tools. Install them separately where you need them
(they need their own drivers, GPUs or compilers, so they can't go inside the installer):

| Tool | Used for |
|---|---|
| Kilosort4 (+ Phy for curation) | spike sorting; the app reads `sorter_output/` |
| SpikeGLX / Open Ephys, CatGT | recording and concatenation; the app reads the `.meta`/OneBox files and the concatenated binary |
| PsychoPy (older recordings) | stimulus presentation; the app reads the CSV logs |
| VisRig + LiveRF | stimulus presentation from now on; the app reads their run logs and battery files |
| Neuropixels Viewer | joins the Open Ephys runs and prepares them for Kilosort (the "prepared folder") |
| DeepLabCut (optional) | pupil tracking; the app reads `…DLC.h5` files where they exist, otherwise it finds the pupil itself |

## Two kinds of recordings

The app picks the reader per session; nothing needs switching.

| | Older recordings | VisRig recordings (from now on) |
|---|---|---|
| Acquisition | SpikeGLX, `D:\NPX\<prefix>_<SEG>_g0` | Open Ephys, one recording per VisRig run |
| Joined for sorting by | CatGT | Neuropixels Viewer *Prepare for sorting* (`recording.json`, `continuous.bin`, `aux.bin`) |
| Stimulus logs | PsychoPy CSVs | VisRig `<run>_run.json`, `_events.csv`, `_ttl.csv`, `_pupil.csv` |
| Timing | OneBox TTL + photodiode (OBX) | each run's VisRig TTL edges matched to the Open Ephys TTL edges (clock fit), photodiode from `aux.bin` |
| Pupil | eye video (`<prefix>_<SEG>.avi`): built-in pupil detection or DeepLabCut `.h5`; timed by the screen video (`_screen.avi`) | VisRig live pupil tracking (`_pupil.csv`) |

### VisRig recordings

1. In Neuropixels Viewer, join the animal's Open Ephys runs (*Prepare for sorting*), sort on Colab and
   curate. Run names follow VisRig's convention, e.g. `2026_12_07_Thy1GCaMP3_WT_SC_C_B1`; the last part
   (`B1`, `G1`, `RFM1`, `P1`, `S1`, `PREF1`) becomes the segment name.
2. **File > New session from Kilosort folder…** and pick the prepared folder (or its `kilosort4`
   folder). The analysis folder becomes `<prepared folder>/analysis`.
3. The VisRig logs are found next to the prepared folder, in a `VisRig/` folder or one animal folder
   below these, or in **Session settings > VisRig / Open Ephys > VisRig data folder**.
4. **Run all missing**. Step 0B reports for every run which TTL line was matched, the clock drift and
   the residual (normally well under 1 ms). Screen geometry, RFM frame count, the frames file and the
   Baden protocol are taken from the VisRig runs (logged when they change a setting).

If one sorting holds runs of two treatments (`C_B1`, `PTX_B1`), the segments keep the treatment in
their name; set the B1 / PD segment names in Session settings accordingly.

## LiveRF recorded battery (Battery tab)

LiveRF's recorded battery (run code `PREF<n>`) plays each target's preferred stimuli and their
opposites at every target at once. Next to the recording, LiveRF saves
`<run name>_LiveRF_battery.json`, which describes every trial. **Battery > Align battery**:

* finds the battery file by run name (or **Choose file…**; when several match you choose one);
* puts every trial on the recording clock: from VisRig's own log of the run when present (exact,
  and a stopped battery is unambiguous), else from the TTL edges (trial *i* = edge *i*, rising and
  falling both count, n + n % 2 edges) with a warning when the count does not match; onsets are
  photodiode-corrected where the patch step is found;
* assigns every unit to a target: the target whose circle (diam/2) contains the unit's RF centre
  (RFM of the same sorting), else the target whose listed channels are next to the unit's peak
  channel; others are "no target" but still listed.

Views: **Alignment** (trials per target, photodiode delay, spacing check), **Targets and units**,
**Unit** (rasters + PSTHs per label, preferred / opposite pairs together), **Pairs** (preferred vs
opposite per unit, index histograms) and **Population table** (sortable, save as CSV; double-click a
unit to open it). Response = rate from the latency (30 ms) to `dur_s` minus the 0.5 s grey before
onset, mean ± SEM over repeats, paired test against baseline. Pair index =
(pref − opp) / (|pref| + |opp|) with a paired test across repeats for `pref_step`/`opp_step`,
`pref_move`/`null_move`, `pref_blobs`/`other_blobs` and `blue_step`/`green_step` (plus a Friedman
test over blue / green / pref). Labels LiveRF adds later get the same per-label analysis automatically.

**Export columns for clustering** (also done by *Export for pooling*) writes
`clustering_export/battery_units.csv` (`pref_target`, `<label>_resp/_sem/_p/_n`,
`pref_<pair>_index/_p`, …); the pooled table joins these columns by unit.

## Anticipation (Anticipation tab)

Does a unit respond before a moving stimulus reaches its receptive field? Analysed for the Baden
moving bars (4 directions), the P1 sweeps (every speed and the large sweep) and the LiveRF battery's
`pref_move` / `null_move`, in old and VisRig recordings alike, for every unit with a fitted RF
(battery: else the LiveRF target circle).

* **RF entry** per trial: when the stimulus edge first touches the RF edge. The RF edge is the 2σ
  contour of the Gaussian RF fit (setting *RF edge*; the RF maps' diameter is 2σ, i.e. a 1σ radius,
  and a stimulus inside the RF's tail already drives the cell, so 1σ would report false
  anticipation). Bars: position along the motion axis (bar half-width added); discs: the 2-D
  contact of the disc with the RF circle. The centre crossing is shown too.
* **Exact timing**: every onset is photodiode-corrected (pipeline step PD, all segments), plus the screen scan-out between the photodiode patch row (−42°) and the RF row
  (top-to-bottom, at the screen refresh rate).
* **Eye movements**: each trial's RF is shifted by the eye position at that moment relative to the
  eye position during RF mapping (VisRig: live pupil tracking in every run; older recordings: the
  eye videos, see *Pupil detection* below; without RF-mapping pupil data, the segment's median).
  Pupil px × *Eye camera deg/px*, signs (*eye x / y sign*) in settings. Positions from different
  sources (DeepLabCut vs the detector) are never mixed: then the segment's own median is used.
* **Onset**: spikes aligned to RF entry, each trial masked before its own stimulus onset; onset =
  first time the smoothed rate stays above the grey pre-stimulus baseline + 3 SD for 30 ms.
* Trials whose stimulus starts less than 50 ms before RF entry are skipped. The LiveRF battery's
  moves currently start about one spot radius outside the target (travel = 1.6 × target), which
  for most units is already inside the 2σ RF edge, so they rarely contribute; a longer `travel`
  in LiveRF (≥ 3 × target diameter) would make them usable for anticipation.
* **Anticipatory** = onset before entry (+ an optional latency allowance) and the rate in the 200 ms
  before entry significantly above baseline (paired across trials).

Views: **Unit** (entry-aligned rasters and PSTHs per direction / speed), **Population** (onset
relative to entry per unit and condition) and **Table** (sortable, CSV, *Export for clustering* →
`clustering_export/anticipation_units.csv`, also written by *Export for pooling* and joined into the
pooled table). All thresholds are in **Session settings > Anticipation**.

## Pupil detection (older recordings)

Each PsychoPy segment folder holds the eye camera video `<prefix>_<SEG>.avi` and the screen video
`<prefix>_<SEG>_screen.avi`. If a DeepLabCut `…DLC.h5` is next to them it is used (setting *Pupil
source*: auto / dlc / detect); otherwise the app finds the pupil itself:

1. **Eye region**: found automatically (the round dark blob that stays in the same place across
   the video), or drawn once with **Set eye region…** (saved for all segments; recommended when
   fur, whiskers or the head-plate are dark too).
2. Per frame, inside the eye: glints are filled in, the pupil is the darkest round blob relative to
   the surrounding iris, kept near the previous frame's pupil; frames where it touches the edge of
   the eye or is not round enough are marked lost and interpolated. Results are cached
   (`pupil_detect_<SEG>.csv`).
3. Frame times come from the screen video's luminance events matched to the photodiode-timed
   stimulus onsets, so the pupil trace is on the same clock as the spikes.

The RF-mapping segments give the reference eye position for the anticipation eye correction.
Check *Eye camera deg/px*, the camera offset and the *eye x / y sign* settings once against your
camera (e.g. look at the eye moving with a known OKN drift direction).

## Quick start (older SpikeGLX recordings)

1. **File > New session from Kilosort folder…** and pick the `sorter_output` folder.
   For the usual layout (`…\<date>_<line>_<region>_concat\ks4_output_concat\sorter_output`)
   the analysis folder (SAVE_DIR), date / mouse line / region, PsychoPy folder and
   frames file are filled in for you. Check the paths (NPX root = `D:\NPX`) and press OK.
   Settings are saved as `sc_session.json` in SAVE_DIR; reopen it with **File > Open session**.
2. **Pipeline** (left): press **Run all missing**. Steps already done (files present in
   SAVE_DIR) show a ✔, so an existing notebook analysis folder opens with everything done.
   | Notebook cell | Step |
   |---|---|
   | 0A | Segment boundaries |
   | 0B | TTL / photodiode edges (B1 photodiode override is in settings) |
   | B1 labelling | Label Baden events (trailing extra edge trimmed) |
   | 0C | Parse PsychoPy |
   | PD | Photodiode-correct all onsets (every segment: P1, gratings, RFM frames, battery) |
   | 7 / 8 / 1B | STAs, RF fits, RF mode → `rf_results_clean.npy` |
3. Use the tabs.

## Tabs

* **Recording** – concatenated binary (from `params.py` `dat_path`, or *Locate binary…*),
  channels coloured by shank and ordered by depth, 300 Hz high-pass + CAR, units drawn on
  their best channel, segment shading and stimulus onsets with condition names.
  Jump to a segment or to trial *n* of any condition; mouse wheel = time,
  Ctrl+wheel = gain. Unit table: click to highlight, ◀/▶ spike to step through its spikes,
  double-click to open it in *Single unit*.
* **Overview** – segment timeline + stimulus sequence (Cell 20), units, B1 vs protocol
  (cells 8-9), photodiode delays.
* **RF maps** – mode maps (1B), interactive click-a-contour STA viewer (30), depth-filtered
  maps (29), example STAs (31), STA browser RFM1 vs RFM2 (75), all STA lags, retinotopy (77),
  contours (78-79).
* **Single unit** – raster + PSTH for any condition with optional PD-corrected onsets (4),
  whole B1 sequence (4C), Baden browser (chirp / step / RF-aligned bar / colour),
  gratings G1 vs G2 (5), raw TTL vs PD-corrected comparison. ← → keys step units.
* **Population** – z-scored heatmaps for any set of conditions (3A/3B), B1 routines (3C),
  sweep heatmaps by speed with RF-edge lines (S1), grating heatmap (6).
* **Baden clustering** – QI, feature vectors, DS/OS (pooled and per-trial baselines),
  colour opponency, SparsePCA + GMM (BIC), cluster traces, profile table, export to
  `clustering_export/` for multi-session pooling.
* **Pickers** – blink/loom and sweep peak pickers (left click mark, right click undo,
  Enter accept + next, S skip, P previous). Saved after every cell to the same
  `blink_loom_picks.json/.csv` and `interactive_picks.json/.csv` files; reopening a cell
  shows its earlier picks.
* **Sweep** – latency vs depth with click-to-exclude (S2/S3, saved to
  `sweep_excluded_cids.json` + `interactive_picks_clean.csv`), depth vs arrival time (S4),
  population summary (S5), per-cell picks (S7) and *Export all cell plots* (S6).
* **Loom** – latency vs depth per condition (L1), on the RF map (L2), several conditions
  with optional hulls / RF-size bars (L3, L4, R1), bar plots (L5), response classes.
* **CCF** – compute spontaneous-segment CCFs (C1), pairs on RF maps (C2/C3), examples (C4),
  z vs distance (C5), far pairs, and any pair you choose.
* **Pupil** – VisRig recordings: the live pupil tracking of each run on the recording clock. Older
  recordings: **Detect + align** finds the pupil in a segment's eye video and puts its frames on
  the recording clock (gratings: drift onsets; P1: blinks + looms; B1: steps + colour flashes;
  RFM / others: frames spread evenly over the segment); **All segments** does every segment with a
  video; **Set eye region…** to draw the box around the eye if the automatic one is wrong.
  **Pupil detection** shows the detected pupil on frames through the video. Per-size mean position, trial browser, raster + pupil,
  neural and OKN oscillation frequency vs grating, reset rate, slow-phase velocity / gain,
  gaze-corrected sweep PSTHs, loom pupil responses.

* **Battery** – the LiveRF recorded battery (see above).
* **Anticipation** – responses before a moving stimulus reaches the RF (see below).
* **Recordings (pooled)** – the list of completed recordings and the classification across
  them (see below).

Every figure has **Save figure** (PNG + EPS into SAVE_DIR) and the matplotlib toolbar.

## Classifying across recordings

1. **Recordings (pooled) > New…** creates a recording list (e.g. `Downloads\neuropixel\sc_recordings.json`).
2. Add recordings with **Scan folder…** (finds every analysis folder with `sc_session.json` or
   `clustering_export/`), **Add recording…** or **Add current session**. Tick the ones to include.
3. **Export missing** runs QI → features → DS/OS → colour → export for every included recording
   that has no `clustering_export` yet (its pipeline must be finished). Recordings exported by
   the old notebook cell still pool; *Re-export selected* adds the colour and speed fields.
4. **Run pooled classification**: SparsePCA + GMM fitted on the pooled QI-pass units (BIC
   picks k, or set a fixed k; BIC searches up to units ÷ *Min units per cluster*, default 10,
   because with few units a diagonal GMM otherwise "wins" by giving single units their own
   cluster); RF-only units are assigned with the same model. Clusters are
   numbered by size.
5. Results go to `<list name>_pooled/` (`pooled_units.csv`, `pooled_meta.json`, …) and each
   recording gets `clustering_export/pooled_cluster_labels.csv`.

The same recording listed twice (same date / line / region) is only used once.

## Notes

* All files are read and written with the notebook's names and formats, so the GUI and
  the notebook can be used on the same folder.
* STA, DS/OS / colour permutation tests and CCFs are vectorised (same seeds and shuffles as the
  notebook loops). Two deliberate differences from the notebook, both found by the validation
  below: (1) the pooled-baseline DS/OS test subtracts the baseline from the shuffled means too
  (the notebook compared baseline-subtracted DSI with a null built from raw rates, which in
  simulation called 50–95 % of weakly responding non-selective cells direction selective);
  (2) the single-session clustering caps k at units ÷ *Min units per cluster* (see above).
* `python tests/validate_pipeline.py` scores the pipeline against the ground truth of the
  synthetic recordings (B1 timing, RF centres, ON/OFF polarity, DS and preferred direction,
  colour opponency, clustering, anticipation, battery assignment, DS test calibration).
* Hard-coded values from the notebook (screen geometry, B1 protocol, OBX channels, PD
  parameters, QI threshold, sign flips, picker conditions, pupil crop / camera offset…)
  are all in **Session settings**.

## Install from source (development)

Needs Python 3.10 or newer (3.11 or 3.12 recommended).

* **Windows:** double-click `Install.bat`. It finds Miniconda/Anaconda, creates a
  `sc_analysis` environment (Python 3.11), installs everything and puts an
  **SC Analysis** shortcut on the desktop. If something fails at start-up, run
  `%LOCALAPPDATA%\SCAnalysis\SC Analysis (console).bat` to see the error.
* **macOS:** double-click `Install.command` (right-click → Open the first time).
* **Any system, by hand:**

  ```bash
  python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  pip install -e .
  sc-analysis                # or: python -m sc_analysis
  ```

### Self-test

```bash
python -m sc_analysis --selftest report.txt          # from source
SC-Analysis --selftest report.txt                     # a built app
```

It writes two small synthetic recordings to a temporary folder (one SpikeGLX + PsychoPy, one
VisRig + Open Ephys, both with a LiveRF battery and some anticipating units), runs the whole
pipeline on each,
opens the main window off-screen, draws every analysis panel, drives both pickers, loads
the trace viewer, aligns the battery, runs the anticipation analysis and the pooled classification
across both, and detects the pupil in the demo eye videos. Exit code 0
means everything worked (takes about 4 minutes). Add `--keep DIR` to keep the demo recordings, e.g. to try the app
without real data.

### Building the app locally

```bash
pip install -r requirements.txt "pyinstaller>=6.10"
python install/ci_version.py 1.2.0          # optional: stamp a version
python -m PyInstaller --noconfirm --distpath dist --workpath build install/sc_analysis.spec
```

This gives `dist/SC-Analysis/` (Windows/Linux) or `dist/SC Analysis.app` (macOS).
`install/windows_installer.iss` (Inno Setup) and `install/make_pkg.sh` wrap them into the
installers.

## Making a release

GitHub builds the installers itself (`.github/workflows/build-installers.yml`) on Windows,
Apple-silicon Mac (`macos-15`) and Intel Mac (`macos-15-intel`). Each build self-tests the
packaged app before the installer is made, so a broken build is never released.

Either:

* **Tag:** in GitHub Desktop, *History* → right-click the commit → *Create Tag…* →
  `v1.2.0` → *Push origin*; or
* **Button:** on github.com, *Actions → Build installers → Run workflow*, type `1.2.0` in
  the **version** box. The release and the tag `v1.2.0` are created for you.

Leave the version box empty to only build and test (the installers are kept as workflow
artifacts for 7 days, no release). The version from the tag is written into the app
(Help → About) and into the file names. After ~15–20 minutes the release with the three
installers appears under **Releases**.

## Licence

MIT, see [LICENSE](LICENSE). © 2026 Gergely Szarka.
