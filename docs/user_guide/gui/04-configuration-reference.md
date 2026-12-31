# 4. Configuration Reference

Field-by-field reference for the TOML sections the GUI edits, grounded in
`sample_config.toml`. For registry
concepts (why sections reference each other by key), read
[Core concepts](03-core-concepts.md) first.

Color fields (contour, label, fill, stroke, text and box colors) take `r, g, b` with
values 0-255. Next to the text field, a colored box shows the color; click it to
choose a color in a dialog (color field, RGB and HSV spin boxes, hex code, screen
picker). Typing `r, g, b` works as before.

## `[data]`

Where images live and where results are written.

```toml
[data]
folders = ["/path/to/experiment/images"]
format = "JPG"
baseline = "/path/to/experiment/images/baseline.JPG"
results = "/path/to/experiment/results"
use_cache = false
```

| Key | Meaning |
|---|---|
| `folders` | List of input image folders. |
| `format` | Image file extension to read. |
| `baseline` | Reference (pre-injection) image, used by most corrections. |
| `results` | Output root — every analysis mode writes under here. |
| `use_cache` | Reuse previously-corrected images if present. |

## `[rig]`

```toml
[rig]
width = 0.92
height = 0.55
dim = "2"
```

Physical dimensions of the imaged domain, in meters. `dim` is `"2"` for a
standard 2D FluidFlower; used to convert pixel ROIs/measurements to physical
units everywhere else in the config.

## Corrections

Applied in the order listed in `active`:

```toml
[corrections]
active = ["curvature", "drift", "patchwise_illumination", "resize", "type"]
```

**`[corrections.type]`** — numeric dtype cast:
```toml
[corrections.type]
target_type = "float32"
```

**`[corrections.drift]`** — colorchecker-based drift correction:
```toml
[corrections.drift]
colorchecker = "upper_right"
```

**`[corrections.curvature]`** — dewarp/crop to rig corners, itself with its
own `active` sub-list (only `crop` is used here) and pixel corner
coordinates from the one-time interactive point-picker:
```toml
[corrections.curvature]
active = ["crop"]

[corrections.curvature.crop]
top_left = ["2", "357"]
bottom_left = ["4432", "341"]
bottom_right = ["4400", "7694"]
top_right = ["18", "7668"]
```
The physical size of the cropped region is `[rig]` width/height, the only place for
it. Older configs may still have `width`/`height` in the crop section; they must equal
`[rig]` (otherwise the rig setup stops with an error) and can be removed.

**`[corrections.patchwise_illumination]`** — flattens lighting using one or
more baseline images, divided into an `nw`×`nw` patch grid:
```toml
[corrections.patchwise_illumination]
baseline_paths = [
  "/path/to/experiment/images/baseline.JPG",
  "/path/to/experiment/images/baseline_late.JPG",
]
nw = 100
eps = 1e-6
```

**`[corrections.color_statistics_illumination]`** — flattens lighting from the
baseline itself: per patch, the median colour of each region (label or facies) is
measured; the colour of every region and the light of every patch are fitted together,
which gives one smooth gain per colour channel. No extra images, and the facies keep
their contrast. At most one illumination correction can be active. See the gallery
example "Illumination correction from colour statistics".
```toml
[corrections.color_statistics_illumination]
regions = "facies"   # or "labels"
labels = [1, 2]      # fit on the sand only, not the air/frame above it
patches = [20, 20]
min_cover = 0.02
smoothing = 0.0
quantiles = [50]     # or [10, 50, 90]: also the dark and bright grains
quantile_weights = "equal"
```
*Quantile levels.* By default the light is fitted on the median colour of each facies.
Further levels of each facies' colour distribution, e.g. `[10, 50, 90]`, add its dark
and bright grains, which see the same light; the gain then holds for more than the
typical colour. With "normal" weights, levels far from the median count less, as they
are noisier. The table `illumination_regions.csv` gets one row per facies and level.

The fields marked "(numerical)" — `min_median`, `map_resolution` — tune the fit and
the interpolation of the gain; the defaults suit all usual rigs. The light itself is
fitted exactly, without iterations to tune.

*Checking the fit.* The rig setup writes `illumination_light.jpg` and
`illumination_regions.csv` to the rig figures. The table gives per facies and channel
the spread of its colour over the rig before the correction and after it (relative and
in colour units); the log prints their mean over the facies. The light map shows the
measured light per patch: it may have steps, while the gain applied to the images
(`illumination_gain.jpg`) is smooth and the same for all facies. The mismatch map is
zero inside a facies by construction and shows only where facies meet; a few percent
there is usual, and it is the colour error left after the correction. A mismatch that
follows the facies boundaries means a facies is not one colour, or the facies respond
differently to the light. A patch counts for a facies once the facies covers `min_cover`
of it (a share, 0-1); where a facies fills only a thin strip of a patch (e.g. just
below the water line), that strip alone decides the light of the patch, so raise
`min_cover` if such strips matter.

**`[corrections.axis_illumination]`** — corrects a light whose colour turns over the
rig, which a gain per channel cannot: per patch, an affine colour map moves points
along the main axis of each region's colours onto their median over the rig. It runs
after the illumination correction above (fitted on the baseline as that one leaves it)
or alone. The rig setup writes `axis_illumination_segments.csv` (tilt and misfit of
each region's points over the patches, before and after) to the rig figures.
```toml
[corrections.axis_illumination]
regions = "facies"
labels = [1, 2]
patches = [10, 20]     # coarser than for the gain per channel
min_cover = 0.02
levels = [10, 50, 90]  # points along the axis
damping = 1.0          # larger: weaker and smoother
```

**`[corrections.resize]`** — downscale for speed:
```toml
[corrections.resize]
mode = "scale"
scale = 0.25
```

## `[restoration]`

Optional restoration of the signal: a list of steps, applied in the given order:
```toml
[restoration]
active = false

[[restoration.steps]]
method = "denoising"
options = { denoiser = "volume_average", rev_size = 0.005 }
```
A step's `method` is one of three categories:
- `resize`: the grid; a coarser resolution by area averaging, for all later steps and
  the rest of the analysis;
- `inpainting`: fills every pixel outside the boolean porosity from the pores around
  them; the pores keep the measured signal;
- `denoising`: smooths the signal on every pixel.

The step methods `volume_average` and `tvd` of earlier versions are denoisers now:
write `method = "denoising"` with `denoiser = "volume_average"` (default) or
`denoiser = "tvd"` in the options.

`denoising` takes the `denoiser` and its options in one table. `volume_average`
averages over a REV of `rev_size` meters (default 0.005) and takes a `weight`, the
pixels that inform the average: `boolean_porosity` (default; the pixels of the boolean
porosity, equally weighted), `image_porosity` (all pixels, weighted by the image
porosity) or `none` (a plain average). This key was called `mask` before; an old `mask`
key is ignored, so the default weight applies: rename it to `weight`. `tvd` is total
variation denoising: it removes noise and keeps sharp fronts; its `weight` is the TV
weight (see the workflows configuration reference for its options):
```toml
[[restoration.steps]]
method = "denoising"
options = { denoiser = "tvd", method = "chambolle", weight = 0.1 }
```
A denoising step changes every pixel; to change only the pixels outside the boolean
porosity, use an `inpainting` step.

The options of a step's method and denoiser share one table, so a file holds the options
of the chosen ones only. In the GUI, a method or denoiser that was not chosen in the file
shows its defaults, not the stored values of the same name (the volume average's
`weight` is not a TV weight); values you type are kept while you switch back and forth,
and a save writes those of the chosen one.

`inpainting` fills every pixel outside the boolean porosity (grains, pixels of uncertain
color and the band at label boundaries) from the pores around them; the pores keep the
measured signal. Its `fill` is `harmonic` (default; each filled pixel is the mean of its
four neighbors, the smoothest fill), `telea` (fast marching from the edge inward; fast),
`navier_stokes` (carries the level lines of the signal into the region), `biharmonic`
(smoother, but can overshoot; slow) or `volume_average` (the mean of the pores in the
REV around the pixel, the holes-only average; `rev_size` in meters, default 0.005; the
REV doubles where it holds no pore, at most 4 times):
```toml
[[restoration.steps]]
method = "inpainting"
options = { fill = "volume_average", rev_size = 0.005 }
```
`telea` and `navier_stokes` take a `radius` in pixels (default 3). The harmonic fill
needs about 0.4 GB of RAM per million pixels of the largest connected region to fill.
`cache_factorization = true` keeps its factorization for the whole run: about 20 times
faster per image, but about 0.3 GB per million filled pixels stay in memory until the
run ends.

After a fill the signal is a pore concentration everywhere, so a later average should
read all pixels (`weight = "none"`); a porosity weight reads only the pores again, and
the fill would be lost:
```toml
[[restoration.steps]]
method = "inpainting"
options = { fill = "harmonic" }

[[restoration.steps]]
method = "denoising"
options = { denoiser = "volume_average", rev_size = 0.005, weight = "none" }

[[restoration.steps]]
method = "denoising"
options = { denoiser = "tvd" }
```

With `weight = "image_porosity"`, pixels with image porosity 0 do not contribute: those
below `[image_porosity] cutoff` and the band at label boundaries
(`[image_porosity] boundary_band`). To weight only the sure pores by their image
porosity, set `[image_porosity] cutoff` to the boolean threshold `tol`. The porosity
weights and masks need **Setup > Image porosity** to have run; `[image_porosity]
method` (default `"none"`: no detection; `"color_statistics"`: patch-wise colour
statistics interpolated smoothly; `"kmeans"`: legacy) sets how the image porosity is
computed, `regions` (`"labels"`, default; `"facies"`; `"global"`: label agnostic) within
which regions pixels are compared, and
the colour calibration and the illumination correction use it only with their
`mask = "boolean_porosity"` (default `"none"`). See the workflows configuration reference
for the options of each method and the `[image_porosity]` section, and the gallery
example "Image porosity: which pixels show the pore space" for the options on an image.

## `[labeling]` and `[facies]`

Map a manually segmented reference image to named geological layers:
```toml
[labeling]
colored_image = "/path/to/experiment/segmented_reference.png"
rtol = 0.001
ensure_connectivity = true
unite_labels = []

[facies]
props = ".../data/facies.csv"

[facies.0]
labels = [1, 2]
[facies.1]
labels = [3]
[facies.2]
labels = [0]
```
`facies.<n>.labels` groups raw segmentation label integers into named facies
(row `n` of `props`'s CSV) — used by `basis = "facies"` color embeddings.

## `[depth]`

```toml
[depth]
measurements_mode = "constant"   # or "Load from CSV"
constant_depth = 0.01            # meters, > 0 ('constant' only)
# measurements = "/path/to/experiment/depth_measurements.csv"  # 'Load from CSV' only
# resolution = [20, 20]                                         # 'Load from CSV' only
```
The depth setup (Setup > Depth) computes the depth map of the rig. In mode
`constant`, the map is filled with `constant_depth`. In mode `Load from CSV`, the
measurements in `measurements` (columns `x`, `y`, `depth`; coordinates in meters)
are interpolated onto a map of `resolution` (height, width in pixels; default
20 × 20).

## `[protocols]`

```toml
[protocols]
imaging_mode = "exif"                 # or "ctime", "Uniform time steps", "Load from CSV"
injection_mode = "Load from CSV"      # default "none" (no injection), or "constant"
injection = "/path/to/experiment/protocols/injection_protocol.csv"
experiment_start = "injection start"  # default "baseline"; or "first image", "image", "date"
pressure_temperature_mode = "constant"  # or "Load from CSV" with pressure_temperature = "<file>.csv"
pressure_bar = 1.013
temperature_celsius = 20.0

[protocols.imaging]
"/path/to/experiment/images" = "/path/to/experiment/protocols/imaging_protocol.csv"
```
`[protocols.imaging]` is **always** a per-folder table — one row per entry in
`[data].folders`, with folder keys that must match exactly (for multiple
folders, a value can also be `["<file>.xlsx", "Sheet1"]`).

An imaging protocol has the column `path` and one time column: dates under
`datetime` (what the modes `"exif"` and `"ctime"` write), or times since the start of
the experiment under `time_s`, `time_min`, `time_h`, `time_hh:mm`, `time_hh:mm:ss` or
`time_dd:hh:mm:ss`, in the formats of the time column of the pressure-temperature
protocol below (in a file of yours, `imaging_mode = "Load from CSV"`). The mode
`"Uniform time steps"` writes either (below). Dates come from the camera clock and
may define the start of the experiment; times since the start cannot. An image keeps
the date of a dated table, and its time is that date minus the start; in a table of
times since the start, its date is the start plus its time.

**Uniform time steps.** For a camera at a fixed rate with an unreliable clock,
`imaging_mode = "Uniform time steps"` writes the imaging protocol of each folder
without reading the files: its images, in the order of their names, at the time of
the first image plus one time step each. Both are required for every folder:

```toml
[protocols]
imaging_mode = "Uniform time steps"
experiment_start = "date"
experiment_start_date = "2026-01-01 12:00:00"

[protocols.imaging]
"/path/to/experiment/images_a" = "/path/to/experiment/protocols/imaging_a.csv"
"/path/to/experiment/images_b" = "/path/to/experiment/protocols/imaging_b.csv"

[protocols.imaging_first_image_time]
"/path/to/experiment/images_a" = "0"                    # a time since the start
"/path/to/experiment/images_b" = "2026-01-01 12:05:00"  # a date

[protocols.imaging_time_step]
"/path/to/experiment/images_a" = "00:10"
"/path/to/experiment/images_b" = "600"
```
The time of the first image is a time since the start of the experiment in S, HH:MM
or HH:MM:SS (`0`, or negative before the start; the protocol gets the column
`time_s`), or a local date without a time zone (the column `datetime`). The time step
is a positive time in S, HH:MM or HH:MM:SS. A time since the start cannot define the
start, so it needs the rule `"date"`, or `"injection start"` with dates in the
injection protocol (below).

**Injection.** By default an experiment has no injection (`injection_mode = "none"`):
no injection protocol. The analyses then write the detected amounts only. Rescaled
products, the comparison and the rule `"injection start"` need an injection protocol
and stop with a message. The calibration shows the detected amounts. An `injection`
file without `injection_mode` stops with a message naming the mode.

In the mode `"constant"`, `injection_rate` (in `injection_rate_unit`, a mass or a
volume rate), `injection_coordinates` (x, y in meters) and the optional
`injection_density` (kg/m3, gives a volume rate a mass) make a single injection from
the start of the experiment (time zero) to the last image; no file of yours is
needed. Choose the start of the experiment accordingly, for example the image or the
date when the injection began. In the mode `"Load from CSV"`, `injection` is a CSV
(or `["<file>.xlsx", "Sheet1"]`) with the columns `id`, `location_x`, `location_y`,
the start and the end of each injection, and a rate column (`rate_kg/s`,
`rate_g/min`, `rate_mL/min`, `rate_sccm` with `density kg/m3`, ...); if it does not
exist yet, the protocol setup writes an empty template to fill in. The start and the
end are dates under the headers `start` and `end`, or times since the start of the
experiment under `start_s`, `start_min`, `start_h`, `start_hh:mm`, `start_hh:mm:ss`
or `start_dd:hh:mm:ss` (the same for `end`), in the formats of the time column of the
pressure-temperature protocol below. The injected amount until an image counts each
injection up to the time of the image, also an injection before time zero.

Like the pressure-temperature protocol below, these are inputs only: the protocol
setup stores the injection protocol in `<results>/setup/protocols/injection.csv`, and
the analyses read only that file. A constant injection is stored in time since the
start (`start_s` = 0, `end_s` at the last image); a file of yours as given (a sheet as
CSV, with its time cells in the format of their header), converted when the analyses
load it.

The pressure-temperature protocol is used for **every** fluid: densities (and, for
CO₂, solubility) depend on pressure and temperature, including their gradients over
the rig height (hydrostatic pressure, temperature gradient). In the mode `"constant"`
(the default), `pressure_bar` and `temperature_celsius` are the state of the whole
run, with the optional gradients `pressure_gradient_bar` (bar per meter of height)
and `temperature_gradient_celsius` (Celsius per meter of height), both 0 by
default; no file of yours is needed. In the mode `"Load from CSV"`,
`pressure_temperature` is a CSV (or `["<file>.xlsx", "Sheet1"]`) with the columns
`pressure_bar`, `temperature_celsius`, `pressure_gradient_bar` and
`temperature_gradient_celsius` and one time column, interpolated in time. The header
of the time column names the format of its values: `datetime` for dates, or the time
since the start of the experiment (below) as `time_s`, `time_min` or `time_h` (a
number of seconds, minutes or hours), or as `time_hh:mm`, `time_hh:mm:ss` or
`time_dd:hh:mm:ss` with all parts (`01:30` for 1 h 30 min under `time_hh:mm`; the
last part may be fractional, and a leading minus counts before the start). A time
with fewer parts than its header names is refused, with its row in the file, not
guessed: `01:30` under `time_hh:mm:ss` may lack the hours or the seconds.

These are inputs only. The protocol setup (`user_interface_preprocessing --protocol`)
stores the protocol in `<results>/setup/protocols/pressure_temperature.csv` as given
(a sheet as CSV, with its time cells in the format of their header), and the analyses
read only that file; run the protocol setup again after changing the inputs. The
analyses convert its times when they load it, so dates count from the start stored
last, while relative times stay with it. A protocol of a single row (as in the mode
`"constant"`, stored at time zero) gives the same state for every image, so images
need no date for it.

**Start of the experiment.** Relative times count from the start of the experiment:
`[[data_interval]]` and the `time` column of the analysis results (in seconds).
`experiment_start` (in the GUI: *Time zero*) chooses the rule that defines it:

- `"baseline"` (the default): the date of `[data].baseline` in the imaging protocols;
- `"first image"`: the earliest image in the imaging protocols, over all folders;
- `"image"`: the date of `experiment_start_image` in the imaging protocols;
- `"injection start"`: the earliest start in the injection protocol (needs
  `injection_mode = "Load from CSV"` with dates under `start`: times since the start
  count from the very start they would define; a constant injection starts at the
  start of the experiment);
- `"date"`: `experiment_start_date`, a local date without a time zone, e.g.
  `"2026-01-01 12:00:00"`.

The dates of images come from the imaging protocols, not from the image files.
The rules `"baseline"`, `"first image"` and `"image"` read them, so they need imaging
protocols with dates; with times since the start, choose `"date"`, or
`"injection start"` with dates in the injection protocol.
The keys `start_reference`, `start_reference_fixed`, `start_reference_image` and
`imaging_interval_seconds` of the former mode `"interval"` are no longer read; remove
them by hand. The protocol setup stores
the start with its rule in `<results>/setup/protocols/experiment.json`
(`{"start": ..., "defined_by": "baseline"}`) and logs it; the analyses read
only that file. If the rule finds no start, for instance `"injection start"` without
injections, the protocol setup stops before it stores the injection and
pressure-temperature protocols; run it again once the inputs are complete. Once the
protocol setup has run, store the start again after changing the rule or its inputs
(`user_interface_preprocessing --experiment-start`): it rereads the protocols,
rewrites `experiment.json` and the stored injection protocol (a constant injection
starts at the start), and needs no `--force`. In the GUI, the rule has its own
step in the preprocessing wizard (*Start of the experiment*), and Preprocessing →
*Start of the experiment*, or the wizard's last step, stores the start again.

When the analyses load the experiment, they work the start out again by the rule of
the config and compare it with `experiment.json`. If the start or the rule differs,
for instance after a change of the rule or its inputs, regenerated imaging
protocols, or a results folder copied from another experiment, they log a warning
with both starts; if the start cannot be worked out (say, the injection file of the
user is gone), they log that it could not be checked. The stored start stays in use
either way: store it again to follow the config.

## Color embedding registry

```toml
[[color_path]]
name = "color_path"
basis = "facies"        # or "labels" (global is not implemented for path)
reference_label = 2
```

The `name` is the registry key: other keys refer to it (`[calibration.color] embedding`,
`[analysis.mass] color`, a format's `cmap`) and it names the results folder
`<results>/color/color_path/<name>`. It may only contain letters, digits, `_` and `-`
(no spaces or dots). Renaming an embedding renames its folder; move an existing
calibration along.

`reference_label` picks the label whose colour path is the default colormap
(`cmap = "color_path.<name>"`) and against which the start values of a new
interpretation calibration are scaled. Choose a facies where the tracer shows its full
colour range. An existing interpretation calibration does not depend on it. Once the
colour paths are calibrated, the GUI shows a dropdown of the calibrated labels with
their colour bands; a label without a colour path is marked red.

Full field set for `color_path` entries (not all used by `sample_config.toml`):
`mode` (`relative`/`absolute`), `baseline`, `data`, `num_segments`,
`ignore_labels`, `resolution`, `threshold_baseline`, `threshold_calibration`,
`rois`, `ignore_baseline_spectrum` (`none`/`baseline`/`expanded`),
`histogram_weighting`, `calibration_mode` (`auto`/`manual`). Two sibling,
simpler embedding types exist: `[color.channel.*]` (single RGB/HSV/LAB
channel) and `[color.range.*]` (bounding box in color space, 3 `[min, max]`
bounds, `"none"` for open bounds). See
[Advanced analysis](05-advanced-analysis.md#calibration-modes) for
`calibration_mode` guidance.

## `[calibration]`

```toml
[calibration.color]
embedding = "color_path"
data_selection = ["calibration"]
baseline = ["baseline"]
rois = ["calibration"]

[calibration.color.color_path]
num_segments = 3
resolution = 21
calibration_mode = "auto"
threshold_baseline = 0.0
threshold_calibration = 1e-6
ignore_baseline_spectrum = "none"
histogram_weighting = "wls"
ignore_labels = [0]

[calibration.mass]
mode = "manual"
threshold = 0.2
data_selection = ["all"]
rois = ["calibration"]
embedding = "color_path"
active = ["contour_smoother_selection"]

[calibration.mass.contour_smoother_selection]
active = false
type = "savitzky_golay"
```
Mass calibration currently supports only color-path embeddings.

**Analysis type.** The top-level `[physics]` section decides how mass is computed in
both mass calibration and mass analysis:

```toml
[physics]
fluid = "co2"    # default when the section is absent; or "tracer"
```

`"co2"` is the multiphase analysis (dissolved concentration, gas saturation, flash);
`"tracer"` is single-phase (no gas phase). The choice selects the interpretation of the
calibration (quantity, closure), which is stored in the calibration folder
(`interpolation/mass` for CO2, `interpolation/concentration_aq` for tracer) and its
metadata, and checked on load. Color paths do not depend on it.

For a tracer, the interactive calibration has no flash sliders and no gas saturation: you
tune the concentration at the key colors (0 to 1) and one contour threshold for
`concentration_aq`, and compare the detected volume with the injected volume. This needs a
volumetric injection rate (`rate_mL/s`, `rate_mL/min` or `rate_mL/hr`) in the injection
protocol; the density column is optional. `volume_unit` (`"auto"`, `"mL"`, `"L"` or `"m3"`)
sets the unit of the volume axis, like `mass_unit` for CO2. The tracer mass is the volume
times the water density, evaluated at the local pressure and temperature.

The sidebar names are the same for every fluid, because the steps do the same thing:
**Calibration > Interpretation** calibrates the color-to-signal interpretation of the
color path (anchored on the injected mass for CO2, the injected volume for tracer), and
**Analysis > Field maps** computes the dense per-pixel fields and their integrals. What a
calibration represents is recorded in its metadata and folder. The fluid only changes the
forms (applied when a config is loaded or saved): for a tracer, the gas-only
`[expert_knowledge]` fields `saturation_g` / `no_saturation_g` are hidden (shown only if
they are set, so that they can be removed).

**Resolution level.** `resolution_level` (1, 2, 4, 8 or 16; default 4) reduces the images
per axis for the calculations of the interactive calibration tool: colours are averaged
over the reduced pixels before they are interpreted. Every Update analyses all calibration
images, so level 4 is about 16 times faster than full resolution (level 1). The mass
curves of a reduced level deviate slightly from full resolution (about 1 % at level 4 in
our test), because the signal is a nonlinear function of the colour. Tune at a reduced
level, then switch to level 1 with the **Resolution** slider of the tool (applied by
**Update**) to check the curves before saving. The stored calibration and the analysis do
not depend on the level. With a restoration, only level 1 is available.

**Ignore mask.** `ignore_mask` (`"norm"` or `"spectrum"`; default `"norm"`) decides which
pixels count as showing no signal; they get the value of the clean state instead of being
projected onto the colour path. `"norm"` ignores pixels whose colour change against the
baseline has a norm below 0.1, the same limit for all labels. `"spectrum"` ignores pixels
whose colour change lies in the colour spectrum of the baseline of their label, which is
measured in the colour path calibration: the limit then follows the actual noise of each
label. The calibration tool uses the choice of the config and stores it with the
calibration; the analysis uses the stored one. The two masks differ in about 1 % of the
pixels, and the detected mass changed by about 1 % in our test, so check (and if needed
tune) a calibration after changing the mask. It applies to linear and spline evaluation
with a baseline spectrum.

## `[roi]`

```toml
[[roi]]
name = "full"
corner_1 = [0.0, 0.0]
corner_2 = [0.92, 0.55]

[[roi]]
name = "calibration"
corner_1 = [0.01, 0.45]
corner_2 = [0.9, 0.0]
```
Coordinates are physical (meters); a corner pair is normalized regardless of
which corner is listed first. Reference by `name` from `analysis.*.roi`,
`color_path.rois`, `analysis.expert_knowledge.*`.

## `[format]`

```toml
[[format]]
name = "jpg"
type = "jpg"
resolution = [1080, 4]
cmap = "color_path.color_path.7"  # color_path.<embedding_id>[.<label>]
keep_ratio = true
quality = 100

[[format]]
name = "csv"
type = "csv"
resolution = [220, 368]
float_format = "{:.3e}"

[[format]]
name = "npz"
type = "npz"
```
Supported `type` values: `jpg`, `png`, `npz`, `npy`, `csv`. Reference by
`name` from any `[analysis.<mode>].formats` list; output goes to
`<results>/<mode>/<type>_<identifier>/` (or `<type>/` when identifier equals
type, as here).

`cmap` (jpg/png) is `matplotlib.<name>` or `color_path.<embedding_id>[.<label>]`.
Recommended: sequential `viridis`, `cividis`, `plasma`, `inferno`, `magma`,
`turbo`, `gray`, `gray_r` for non-negative quantities (mass, concentration, saturation);
diverging `coolwarm`, `seismic`, `berlin`, `managua` for signed quantities such
as differences. Any other matplotlib name works too. Calibrated colour paths
reproduce the dye colours seen in the rig. In the GUI, `cmap` is a dropdown
with a colour band per option: the maps above and the calibrated colour paths
of the saved config. Other names can be typed in (unknown names turn red);
empty means the default colormap.

## `[analysis]`

Each mode owns its own `data_selection` and `formats`.

**`[analysis.mass]`**
```toml
[analysis.mass]
data_selection = ["calibration"]
formats = ["jpg"]
export = [
  "concentration_aq", "mass", "rescaled_concentration_aq",
  "rescaled_saturation_g", "saturation_g",
]
roi = ["full"]
embedding = "color_path"
color = "color_path"
```
`export` controls which scalar products are written (default: `mass` only).
Full list of supported values:
`mass`, `rescaled_mass`, `extensive_mass`, `extensive_rescaled_mass`,
`mass_g`, `rescaled_mass_g`, `extensive_mass_g`, `extensive_rescaled_mass_g`,
`mass_aq`, `rescaled_mass_aq`, `extensive_mass_aq`, `extensive_rescaled_mass_aq`,
`saturation_g`, `rescaled_saturation_g`, `concentration_aq`,
`rescaled_concentration_aq`. `mass_g` is the mass in the gas phase and `mass_aq` the
dissolved mass (together the total `mass`); the gas modes need a fluid with a gas phase.

**`[analysis.segmentation]`** — see
[Advanced analysis](05-advanced-analysis.md#segmentation-contours) for the
full contour-styling field set (thresholds, color, alpha, linewidth, value
labels).

**`[analysis.fingers]`** — see
[Advanced analysis](05-advanced-analysis.md#finger-detection).

**`[analysis.thresholding]`**, **`[analysis.volume]`**, **`[analysis.cropping]`**,
**`[analysis.expert_knowledge]`** — not configured in `sample_config.toml`; see
[Advanced analysis](05-advanced-analysis.md) and the [DarSIA config
reference](https://github.com/pmgbergen/darsia/blob/dev/src/darsia/presets/workflows/doc/config-reference.md)
for their fields.

## `[helper]`

```toml
[helper]
data_selection = ["baseline"]

[helper.roi]
mode = "none"
data_selection = ["baseline"]

[helper.roi_viewer]
data_selection = ["baseline"]

[helper.results]
mode = "mass"
data_selection = ["baseline"]
format = "npz"
roi = ["calibration"]

[helper.color]
data_selection = ["all"]
```
Top-level `[helper] data_selection` is a fallback used when a sub-section
omits its own. `helper.roi.mode` accepts `none`, `concentration_aq`,
`saturation_g`, `mass`/`mass_total`, `mass_g`, `mass_aq`, `rescaled_mass`,
`rescaled_mass_g`, `rescaled_mass_aq`, `rescaled_saturation_g`,
`rescaled_concentration_aq`.

## `[options]`

```toml
[options.setup]
show_plots = false
[options.calibration]
show_plots = false
[options.analysis]
show_plots = false
random_traverse = false
stream_preview = true
[options.helper]
show_plots = false
```
Per-phase toggles; `stream_preview` feeds the GUI's Streaming Preview dock.

## `[video]`

Builds protocol-time-ordered MP4/GIF media from stored analysis images:
```toml
[video.source]
folder = "cropping/jpg"
extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
recursive = false
sorting = "name"

[video.output]
formats = ["mp4"]
fps = 6.0
codec = "mp4v"
quality = 100

[video.overlay]
show_elapsed_time = false
show_note = true
note = "FluidFlower BC02"
font_scale = 0.5
text_color = [255, 255, 255]
box_enabled = true
box_color = [0, 0, 0]
box_alpha = 0.4
```
Output is written to `<results>/videos/`. Run from **Utils** in the sidebar.

## `[download]`

```toml
[download]
skip_existing = true
data_selection = ["baseline"]
```
Optional utility for pulling remote image data into `[data].folders` before
running the pipeline.

## Where to go from here

[Advanced analysis](05-advanced-analysis.md) covers the fields left out
above: segmentation value labels, thresholding layers, expert-knowledge ROI
constraints, and calibration-mode tradeoffs.
