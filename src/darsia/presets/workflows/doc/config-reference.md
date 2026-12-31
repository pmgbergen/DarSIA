# Configuration Reference

This is the user-facing map of workflow TOML sections currently loaded by `FluidFlowerConfig` and workflow interfaces.

## Core sections
- `[data]`: image folder(s), baseline image name, results folder, optional cache toggles.
- `[rig]`: geometry metadata (`dim`, `width`, `height`, optional `path`).
- `[corrections]`: type/resize/drift/curvature/color/relative_color/illumination settings
  (illumination: see "Illumination corrections").
- `[restoration]`: restoration steps (resize, inpainting, denoising: volume averaging or
  TVD) in free order.
- `[labeling]`: colored label image and generated labels artifact.
- `[facies]`: facies properties and mapping to labels.
- `[depth]`: a constant depth (`measurements_mode = "constant"`, `constant_depth`) or depth measurements (`"Load from CSV"`, `measurements`), the depth-map path, and the resolution of the depth map.
- `[protocols]`: imaging, injection (by default none: `injection_mode = "none"`), blacklist, pressure_temperature inputs, imaging setup mode, and the rule for the start of the experiment.
- `[color]`: centralized color embedding registry (`[color.path.*]`, `[color.range.*]`, `[color.channel.*]`).
- `[calibration]`: calibration entrypoints (`[calibration.color]`, `[calibration.mass]`).
- `[analysis]`: analysis data and feature-specific subsections.
- `[expert_knowledge]`: optional positive/negative ROI constraints for
  saturation/concentration, shared by both analysis and calibration.
- `[format]`: named export-format presets for analysis image outputs.
- `[helper]`: optional helper workflows (ROI, ROI viewer, results, color).
- `[download]`: download utility config (optional).
- `[utils]`: optional utility defaults (calibration bundle import/export paths).

### Protocol setup mode
Optional key under `[protocols]`:

```toml
[protocols]
imaging_mode = "exif" # or "ctime", "Uniform time steps", "Load from CSV"
```

Default is `"exif"` to match the setup protocol extractor behavior. The modes `"exif"`
and `"ctime"` read each image's date and write it under `datetime`; in the mode
`"Load from CSV"` the imaging protocols are files of yours, left untouched.

The mode `"Uniform time steps"` reads no files: the images of a folder, in the order
of their names, get the time of the first image plus one time step each. Both are
required for every folder:

```toml
[protocols.imaging_first_image_time]
"/data/run_a" = "0"                    # a time since the start: column time_s
"/data/run_b" = "2026-01-01 12:05:00"  # a date: column datetime

[protocols.imaging_time_step]
"/data/run_a" = "00:10"
"/data/run_b" = "600"
```

Times are in S, HH:MM or HH:MM:SS (a time of the first image may be 0, or negative
before the start); a date has no time zone; the time step is positive. A time since
the start needs the rule `experiment_start = "date"`, or `"injection start"` with
dated injections (below).

`[protocols].imaging` is always a per-folder table — one row per entry in `[data].folders`,
even with a single folder. Folder keys must exactly match `[data].folders`:

```toml
[data]
folders = ["/data/run_a"]

[protocols.imaging]
"/data/run_a" = "/protocols/imaging_a.csv"
```

For multiple folders, add one row per folder:

```toml
[data]
folders = ["/data/run_a", "/data/run_b"]

[protocols.imaging]
"/data/run_a" = "/protocols/imaging_a.csv"
"/data/run_b" = ["/protocols/imaging_b.xlsx", "Sheet1"]
```

### Start of the experiment
Relative times count from the start of the experiment. Optional keys under
`[protocols]` choose what defines it:

```toml
[protocols]
experiment_start = "baseline"        # default: date of [data].baseline in the imaging protocols
# experiment_start = "first image"   # earliest image in the imaging protocols
# experiment_start = "image"         # with experiment_start_image = "<image>"
# experiment_start = "injection start" # earliest injection start; needs injection_mode = "Load from CSV"
# experiment_start = "date"          # with experiment_start_date = "2026-01-01 12:00:00"
```

The dates of images come from the imaging protocols; `experiment_start_date` has no
time zone. The protocol setup stores the start and its rule in
`<results>/setup/protocols/experiment.json`, and stops if the rule finds no start.
Once the protocol setup has run, `user_interface_preprocessing --experiment-start`
stores the start again after changing the rule or its inputs, without regenerating
the protocols.
The keys `start_reference`, `start_reference_fixed`, `start_reference_image` and
`imaging_interval_seconds` of the former mode `"interval"` are no longer read; remove
them by hand.

## Utils section
Optional keys for utility workflows:

```toml
[utils.calibration]
export_bundle = "/absolute/path/to/calibration_bundle.zip"
import_bundle = "/absolute/path/to/calibration_bundle.zip"
```

Legacy flat keys are also supported:

```toml
[utils]
export_calibration_bundle = "/absolute/path/to/calibration_bundle.zip"
import_calibration_bundle = "/absolute/path/to/calibration_bundle.zip"
```
- `[video]`: media utility config for protocol-time ordered MP4/GIF generation.

## Image porosity section
The image porosity marks pixels of the baseline that show the usual (pore space) colour
of their facies (1) and pixels that do not (0): grains, dark spots, reflections, and
pixels near label boundaries, which mix the colours of two facies. It is not the
physical porosity of the facies properties. The setup step "Image porosity" (GUI:
Setup > Image porosity; CLI: `user_interface_setup --image-porosity`, also run by
`--all` after the rig) computes it from the rig's color-corrected baseline and labels
and stores it in `<results>/setup/image_porosity/<method>/`, with `metadata.json` and
figures.
`[image_porosity]` only says how it is computed:
```toml
[image_porosity]
method = "kmeans"      # "none" (default): no detection, ones; or "color_statistics"
regions = "labels"     # compare pixels within: "labels" (default), "facies", "global"
tol = 0.9              # boolean porosity: image porosity > tol
cutoff = 0.3           # values below become 0
boundary_band = 5      # pixels on each side of label boundaries set to 0; 0: none

[image_porosity.kmeans]
patches = [10, 10]
num_clusters = 5
tol_color_distance = 0.1
tol_color_gradient = 0.02

[image_porosity.color_statistics]
statistic = "axial"    # or "isotropic"
patches = [20, 20]
min_cover = 0.02       # share of a patch a label must cover for its own fit
smoothing = 0.0        # Gaussian smoothing of the patch values, in patches
noise_percentile = 90  # percent (0-100); local distances below: 1
key_percentile = 99.5  # percent, >= noise_percentile + 1; above: 0, linear between
dark = true            # axial only (GUI: shown for axial): darker, brighter, off axis
bright = true
side = true
```
- The options shown on an example image: docs gallery, "Image porosity: which pixels
  show the pore space" (`examples/porosity/plot_image_porosity.py`).
- Steps: the method (`"none"`: ones), then `cutoff`, then `boundary_band`. A missing
  section means the defaults (ones with the band).
- Methods: `"kmeans"` clusters the colours per patch and label and interpolates between
  the dominant colour (1) and an outlier colour (0) with a Gaussian kernel (legacy;
  slow, patchwork). `"color_statistics"` fits colour statistics per patch and label and
  interpolates them smoothly (cubic splines through the patch centres, linear beyond),
  so they follow illumination trends; each pixel is scored against the statistics of
  its label at its location: 1 up to the `noise_percentile` of the local distances from
  the typical (median) colour, 0 from the `key_percentile` on, linear in between. The
  score says how far a pixel can be trusted to show the pore space; it is no grain
  fraction. `statistic = "axial"` measures the distance along the main colour axis of
  the facies, darker (`dark`) or brighter (`bright`), and off it (`side`: other hue);
  `"isotropic"` the distance in any direction. The options table is
  `ColorStatisticsConfig` (`config/color_statistics.py`), usable elsewhere.
  Each method keeps its own options table and output folder.
- Regions (`regions`): the methods compare pixels within each region (above: "per
  label"). `"labels"`: the segments (default; tighter statistics where segments of one
  sand differ in illumination or packing); `"facies"`: groups of labels of one sand type
  (`[facies]`; the labels without a facies file), more pixels per patch; `"global"`: the
  whole image as one region (label agnostic). The boundary band always follows the label
  boundaries. Stored in `metadata.json`.
- Boolean porosity: image porosity > `tol`. `tol` is applied when reading, so it
  changes without a new setup; `method`, `regions`, `cutoff`, `boundary_band` and the
  method options need the step to run again.
- Whether the image porosity is used is decided by each consumer. One vocabulary:
  `"image_porosity"` is the continuous map, `"boolean_porosity"` the map > `tol`,
  `"none"` not used.
  - restoration: the `denoising` step with `denoiser = "volume_average"`, option
    `weight = "none" | "image_porosity" | "boolean_porosity"` (default
    `"boolean_porosity"`), with `denoiser = "tvd"`, option `weight = "image_porosity"`
    / `"boolean_porosity"`; an `inpainting` step fills the pixels outside the boolean
    porosity;
  - `[calibration.color] mask = "none" | "boolean_porosity"` (default `"none"`: all
    pixels of the ROIs): calibrate on the boolean porosity only;
  - `[corrections.illumination] mask = "none" | "boolean_porosity"` (default
    `"none"`): fit the illumination correction on the boolean porosity of the method,
    computed in the rig setup on the current baseline (before cutoff and band), with
    the `[image_porosity] regions`. Its own `regions = "labels" | "facies" | "global"`
    (default `"labels"`) says which regions the IDs in its `labels` key refer to when
    drawing sample squares (`"global"`: ID 0 = the whole image).
- The former switch `active` is read with a warning: `false` as `method = "none"`,
  `true` as the given method (`"kmeans"` if none); the GUI drops it when it loads the
  config. The other former keys (`mode`, flat `patches`, `num_clusters`,
  `sample_width`, ...) are errors.

## Illumination corrections
At most one of `[corrections.illumination]`, `[corrections.patchwise_illumination]`
and `[corrections.color_statistics_illumination]` may be active; the rig setup stops
with an error otherwise. They are fitted on the shape-corrected baseline in the rig
setup and applied to every image after the shape corrections.

```toml
[corrections.color_statistics_illumination]
regions = "facies"   # or "labels", "global"
labels = [1, 2]      # region IDs to fit the light on; empty (default): all
rois = []            # [[roi]] keys to fit inside; empty (default): everywhere
no_rois = ["water"]  # [[roi]] keys never to fit on; empty (default): none
patches = [20, 20]
min_cover = 0.02
smoothing = 0.0      # in patches
quantiles = [50]     # levels (percent) per channel; [50] (default): the median
quantile_weights = "equal"  # or "normal"
# Numerical options (optional; the defaults suit all usual rigs):
min_median = 1e-3    # lower bound of the median colours (colours in [0, 1])
map_resolution = 0.125  # raster of the gain, fraction of the image resolution
```
- Idea: one region has one true colour, so its local median colour follows the light,
  and the light does not depend on the region. The median colour of each region is
  fitted per patch (`PatchwiseColorStatistics`, as the image porosity
  `"color_statistics"`). Per colour channel, `log median_k(patch) = colour_k +
  light(patch)` is fitted by weighted least squares (weights: pixels x median^2, the
  inverse variance of the log median); patches shared by two regions tie their colours
  together, so light differences across region boundaries are found too. The gain
  `exp(-light)` has mean 1 (the overall brightness is kept) and is interpolated smoothly
  in log space (cubic spline through the patch centres, linear beyond), so it stays
  positive.
- No optimisation and no porosity mask; the median is robust to grains as long as the
  pore colour dominates a patch. Only the gain grid and the fit diagnostics are stored
  (a few kB); applying it costs about 0.1 s per 35-Mpx image. Shown on an example
  image: docs gallery, "Illumination correction from color statistics"
  (`examples/corrections/plot_illumination_correction.py`); the model, the fit and the
  assumptions as formulas: Notes of `darsia.ColorStatisticsIlluminationCorrection`.
- `quantiles`: levels (percent) of each region's colour distribution per channel,
  each fitted as a colour of its own under the same light: a coarse histogram of the
  region (its quantile function sampled at the levels; the median is the 50 % level).
  `[10, 50, 90]` adds the dark and the bright grains to the median, so the gain is not
  tuned to the typical colour alone. `quantile_weights = "normal"` weights the levels by
  their sampling noise (0.54 at 10 and 90 %, 1 at the median); `"equal"` (default)
  counts them alike. Levels close to 0 or 100 % pick up outliers (reflections, other
  grains). Cost: only the per-channel quantiles are computed (`ChannelQuantiles`, no
  colour axis); more levels add little time and no memory.
- Diagnostics in the rig figures folder (`setup/rig/figures/`), also logged:
  - `illumination_gain.jpg`: the gain (mean of R, G, B);
  - `illumination_corrected_baseline.jpg`: the baseline times the gain, with the edge
    of the fitted area (`rois`, `no_rois`) as a white line;
  - `illumination_light.jpg`: the fitted light per patch and channel (percent from
    the mean) and the RMS residual per patch;
  - `illumination_regions.csv`: per region and level (column `reference`, e.g. `q50`)
    the pixels, patches, colour under the mean
    light (R, G, B), and per channel the spread of its colour over its patches before
    the correction (`before_r_percent`, ...: the light it sees over the rig) and after
    it (`after_r_percent`, ...: the colour error left), also in colour units 0-1
    (`before_r`, `after_r`, ...). The residual is measured on the fitted colours
    (zero in patches with a single region), so it is a lower bound of the error for
    other colours. A large residual means the region is not one colour (e.g. a colour
    checker inside a facies) or the light is not multiplicative there (stray light).
    The log has the same per region, and the mean over the regions (weighted by
    pixels) before and after.
  - A warning if regions and patches fall into separate groups that share no patch:
    their light levels relative to each other are then not determined.
  With `show_plots`, the gain and the light/residual figure are shown.
- `regions`: `"facies"` (default; the labels if there is no facies file) or
  `"labels"`; `"global"` treats the whole image as one colour and only suits a uniform
  rig. Facies tie layers of the same sand together, which fixes the light between them
  directly. With labels, the light from one layer to the next is only fixed through
  the patches on their boundaries, so a real colour trend inside a thick layer is read
  as light (shown in the gallery example, section "Same sand, one region").
- `labels`: the region IDs the light is fitted on. Leave out regions that are not sand
  of one colour, e.g. the air, frame and colour checker above the sand (often region
  0): they are clipped, black or many colours and give wrong gains near the edges. The
  gain applies to the whole image. `patches`, `min_cover`, `smoothing` as in
  `[image_porosity.color_statistics]` (a patch counts for a region if the region
  covers at least the share `min_cover` of it).
- `rois`, `no_rois`: keys of box or polygon `[[roi]]` entries (see the ROI reference).
  The light is fitted inside the union of `rois` (empty: everywhere) and never inside
  the union of `no_rois`; pixels outside count for no region, and the gain applies to
  the whole image. They leave out areas of another material that `labels` cannot,
  because the segmentation merges them with a sand layer: the water above the sand,
  the meniscus, a colour checker. Grains stay in; this is not a porosity mask. The
  setup stops with an error if no pixel is left.
- Numerical options: `min_median` (positive) bounds the medians so their log is
  finite (bounded medians get almost no weight). The light is fitted exactly (a
  small linear system, no iteration). The gain is evaluated on a raster at
  `map_resolution` of the image resolution (in (0, 1]; 1: every pixel) and
  interpolated bilinearly to the image; keep the raster step, 1 / `map_resolution`
  pixels, well below the patch size. `map_resolution` is stored with the correction.
- `[corrections.illumination]` (k-means colours of random squares, optimisation, one
  scalar factor) and `[corrections.patchwise_illumination]` (mean colour per patch
  against one global mean, which flattens facies contrast too) remain available.

### Axis-based illumination correction
`[corrections.axis_illumination]` corrects what a gain per channel cannot: a light
whose colour turns over the rig, e.g. two lamps of different spectra seen through
camera channels with overlapping sensitivities. It is not one of the illumination
corrections above: it runs after the active one (fitted on the baseline as that one
leaves it) or alone, and before the colour correction.
```toml
[corrections.axis_illumination]
regions = "facies"     # or "labels", "global"
labels = [1, 2]        # region IDs to fit the map on; empty (default): all
rois = []              # [[roi]] keys to fit inside; empty (default): everywhere
no_rois = []           # [[roi]] keys never to fit on
patches = [10, 20]
min_cover = 0.02
levels = [10, 50, 90]  # points along the axis (percent); at least two
damping = 1.0          # larger: smoother and weaker
# Numerical option (optional):
map_resolution = 0.125  # raster of the map, fraction of the image resolution
```
- Idea: the colours of one region in one patch lie close to a line (sand colour,
  darker and brighter grains). The points at `levels` along the main axis of that
  line (`AxisQuantiles`) follow any affine colour map exactly; their median over the
  region's patches is the reference. Per patch, an affine map `c -> expm(Lambda) c + b`
  moves the points of all regions in the patch onto their references (weighted least
  squares, first order in Lambda). Lambda and b are interpolated between the patch
  centres; the map is invertible everywhere (det = exp(tr Lambda) > 0). Notes of
  `darsia.AxisIlluminationCorrection`.
- `damping`: pulls Lambda towards zero (a ridge penalty), relative to the spread of a
  patch's points. With one region in a patch, its points lie on one line and fix the
  map only along it; the damping keeps the directions across unchanged. Larger:
  smoother and weaker; raise it (up to about 3) if tracer colours ripple.
- `regions`: as above. Each region's reference is its median over its own patches,
  so light that differs from one region to another (e.g. darker lower layers) stays
  in the references and is not corrected; facies tie the layers of one sand together.
- `patches`: coarser than for a gain per channel (the main axis needs more pixels than
  a median). Patches without enough pixels of any region take the map of their
  neighbours; beyond the outer patch centres the map continues linearly, so leave
  shadows at the frame out of the fit (`rois`, `no_rois`).
- Diagnostics in the rig figures folder: `axis_illumination_map.jpg` (size of
  Lambda), `axis_illumination_corrected_baseline.jpg` (with the edge of the fitted
  area) and `axis_illumination_segments.csv`: per region, the tilt (degrees) of its
  segment over the patches and the misfit of its points (%), median and 90th
  percentile, on the baseline before and after the correction.
- Cost: applying it takes about 0.5 s per 35-Mpx image. Evaluating the map on its
  raster (a matrix exponential per raster cell) is a one-time cost, not per image:
  once at setup and once at the first image after a stored rig is loaded; tens of
  seconds on a full-size photo at the default `map_resolution = 0.125`.

## Restoration section
The restoration acts on the signal, before the flash, and on the images of color
modes. It is a list of steps, applied in the given order; a method may occur more
than once.
```toml
[restoration]
active = true  # optional; false skips the restoration

[[restoration.steps]]
method = "resize"
options = { mode = "scale", scale = 0.2 }

[[restoration.steps]]
method = "denoising"
options = { denoiser = "tvd", method = "chambolle", weight = 0.1 }
```
- `method` of a step, one of three categories (the step methods `volume_average` and
  `tvd` of earlier versions are the denoisers of `denoising`):
  - `"resize"`: changes the resolution by area averaging. Options as for
    `[corrections.resize]`: `mode = "scale"` with `scale`, or
    `mode = "target_shape"` with `target_shape = [rows, cols]`.
  - `"denoising"`: smooths the signal on every pixel. Option `denoiser`, with the
    denoiser's options in the same table:
    - `"volume_average"` (default): averages over a representative elementary
      volume; options `rev_size` in meters, `weight` (the pixels that inform the
      average; default `"boolean_porosity"`: the pixels of the boolean porosity,
      equally weighted, so only sure pore pixels inform the pore concentration,
      whatever a mixed pixel shows; `"image_porosity"`: weighted by the stored image
      porosity, see the image porosity section, so pixels below `[image_porosity]
      cutoff` and the band at label boundaries do not contribute; set `cutoff` to `tol`
      to weight only the sure pores by their image porosity; `"none"`: plain average,
      the weight to use after an `inpainting` step, since the porosity weights read
      only the pores; called `mask` before, an old `mask` key is ignored and the
      default applies). Where the REV around a pixel holds no weight (a hole larger
      than the REV), the REV doubles there until it does, at most 4 times (16 REVs);
      pixels still without weight get 0.
    - `"tvd"`: total variation denoising; options `method`, `weight` (the TV weight: a
      number, `"image_porosity"` or `"boolean_porosity"`), `max_num_iter`, `eps`,
      `omega`, `regularization`.
  - `"inpainting"`: fills every pixel outside the boolean porosity from the pores
    around them; the pores keep the measured signal bit for bit. Options `fill`
    (`"harmonic"`, default: the Laplace equation, each filled pixel the mean of its
    four neighbors, `darsia.HarmonicInpainting`; `"telea"`: fast marching;
    `"navier_stokes"`; `"biharmonic"`: smoother, may overshoot, slow;
    `"volume_average"`: the mean of the pores in the REV around the pixel, the
    holes-only average, `darsia.VolumeAveraging` with the boolean porosity as weight
    and its complement as mask), `rev_size` in meters (`"volume_average"`; default
    0.005), `radius` in pixels (`"telea"`, `"navier_stokes"`; default 3) and
    `cache_factorization` (`"harmonic"`; default false). The harmonic fill needs about
    0.4 GB per million pixels of the largest connected region to fill; with
    `cache_factorization` its factorization stays in memory for the whole run (about
    0.3 GB per million filled pixels), and each image only solves (pt: 2 s instead of
    41 s). The pixels filled are grains, pixels of uncertain color and the band at
    label boundaries.
- `active` of a step (optional, default true): false skips the step and keeps its
  values.
- The porosity weights and the inpainting step need the setup step "Image porosity"
  to have run (see the image porosity section).
- **Resolution:** after a resize step, all later steps and the rest of the analysis
  (flash, expert knowledge, mass) work on the new grid. The rig data they use
  (porosity, masks, labels of expert knowledge regions, pressure and
  temperature) is taken on that grid with `darsia.transfer`: labels and masks at the
  center of each pixel, fields by area averaging. The REV size of a volume average is
  in meters, so it covers the same area on any grid. A resize averages the
  signal of grains and pores alike, so steps that use the image porosity (a porosity
  `weight` or an inpainting step) cannot take the grains out after it; the factory
  warns about that order. To keep the grains out, put the resize after these steps.
- **Single method:** `[restoration] method = "..."` with `[restoration.options]` is
  read as one step (the form before the list of steps). A file uses either the steps
  or a single method, not both.
- **Color modes** (an analysis `mode` naming a color embedding, e.g. in segmentation,
  thresholding or fingers): the embedding's image is restored with the same steps,
  so all mode images share the result grid.

## Shared data registry (recommended)
Define reusable selections in top-level `[data]` subsections:
- `[data.interval.<key>]`
- `[data.time.<key>]`
- `[data.path.<key>]`

Then reference these keys from workflow sections (for example `color.path.<id>.data = ["calib_a"]`).

## ROI registry
Define reusable ROI entries under top-level `[roi.<key>]` and reference keys from:
- `analysis.mass.roi = ["roi_key"]`
- `analysis.volume.roi = ["roi_key"]`
- `analysis.fingers.roi = ["roi_key"]`
- `expert_knowledge.saturation_g = ["roi_key"]`
- `expert_knowledge.concentration_aq = ["roi_key"]`
- `color.path.<id>.rois = ["roi_key"]`
- `color_to_mass.rois = ["roi_key"]`

## Format registry
Define reusable export presets under top-level `[format.<type>.<identifier>]`.
Supported `<type>` values:
- `jpg`
- `png`
- `npz`
- `npy`
- `csv`

Example:
```toml
[format.jpg.4k]
resolution = [2160, 4096]
cmap = "matplotlib.viridis"

[format.npy.my_npy]
dtype = "np.float32"
```

Use these identifiers in each `[analysis.<mode>].formats`:
```toml
[analysis.mass]
data_selection = ["analysis_set"]
formats = ["my_npy", "4k"]
```

Outputs are written to `<type>_<identifier>` subfolders (for example `jpg_4k`).

## Analysis subsections

Each analysis mode owns its own `data_selection` and `formats`:

- `[analysis.cropping]`: cropping image selection and output formats
  - `data_selection`: image set to analyze
  - `formats`: output format identifiers
  - `filter_background`: stretch each color channel to its full range in the pictures
    (JPG/PNG, preview); NPZ/NPY exports keep the original values (default `false`)
- `[analysis.mass]`: mass analysis and optional ROIs
  - `data_selection`: image set to analyze
  - `formats`: output format identifiers
  - Optional `export` controls which scalar products are written to disk.
    - Default (`None`): `["mass"]`
    - Supported values:
      - `mass`
      - `rescaled_mass`
      - `extensive_mass`
      - `extensive_rescaled_mass`
      - `mass_g`
      - `rescaled_mass_g`
      - `extensive_mass_g`
      - `extensive_rescaled_mass_g`
      - `mass_aq`
      - `rescaled_mass_aq`
      - `extensive_mass_aq`
      - `extensive_rescaled_mass_aq`
      - `saturation_g`
      - `rescaled_saturation_g`
      - `concentration_aq`
      - `rescaled_concentration_aq`
    - Values are parsed case-insensitively.
  - Outputs are written per selected product with split format folders:
    - `<results>/mass/{npz,jpg}/`
    - `<results>/rescaled_mass/{npz,jpg}/`
    - `<results>/extensive_mass/{npz,jpg}/`
    - `<results>/extensive_rescaled_mass/{npz,jpg}/`
    - `<results>/mass_g/{npz,jpg}/`
    - `<results>/rescaled_mass_g/{npz,jpg}/`
    - `<results>/extensive_mass_g/{npz,jpg}/`
    - `<results>/extensive_rescaled_mass_g/{npz,jpg}/`
    - `<results>/mass_aq/{npz,jpg}/`
    - `<results>/rescaled_mass_aq/{npz,jpg}/`
    - `<results>/extensive_mass_aq/{npz,jpg}/`
    - `<results>/extensive_rescaled_mass_aq/{npz,jpg}/`
    - `<results>/saturation_g/{npz,jpg}/`
    - `<results>/rescaled_saturation_g/{npz,jpg}/`
    - `<results>/concentration_aq/{npz,jpg}/`
    - `<results>/rescaled_concentration_aq/{npz,jpg}/`
- `[analysis.volume]`: volume analysis and optional ROIs
  - `data_selection`: image set to analyze
  - `formats`: output format identifiers
- `[analysis.segmentation]`: contour layer configuration(s)
  - `data_selection`: image set to analyze
  - `formats`: output format identifiers
  - `[analysis.segmentation.aqueous]` and `[analysis.segmentation.gas]` define layer thresholds
  - `filter_background`: draw the contours on a copy of the image with each color channel
    stretched to its full range (display only; default `false`)
- `[analysis.thresholding]`: threshold selected analysis modes and export mask previews
  - `data_selection`: image set to analyze
  - `formats`: output format identifiers
  - `filter_background`: as for segmentation, for the overlays and the live preview
  - `[analysis.thresholding.layers.<name>]` defines each threshold layer
- `[analysis.fingers]`: finger detection mode/threshold and optional ROIs
  - `data_selection`: image set to analyze
  - `formats`: output format identifiers
  - `filter_background`: as for segmentation, for the result plots (tips, fjords,
    skeleton, paths); detected fingers and statistics are unchanged

## Helper subsections
- `[helper.roi]`: interactive ROI assistant on selected data.
  - `mode` (default `none`): one of
    - `none`
    - `concentration_aq`
    - `saturation_g`
    - `mass` (alias for `mass_total`)
    - `mass_total`
    - `mass_g`
    - `mass_aq`
    - `rescaled_mass`
    - `rescaled_mass_g`
    - `rescaled_mass_aq`
    - `rescaled_saturation_g`
    - `rescaled_concentration_aq`
  - `data`: selector key or keys resolved from top-level `[data.*]` registry.
- `[helper.color]`: interactive color histogram helper.
  - `data`: selector key(s) resolved from top-level `[data.*]` registry.
  - if omitted, falls back to `[helper] data = ["data_key"]`.
  - supports RGB/HSV histograms and absolute/relative display.
- `[helper.roi_viewer]`: interactive ROI viewer for ROI registry entries.
  - `data`: selector key or keys resolved from top-level `[data.*]` registry.
  - ROI selector in the viewer supports `all`, `none`, and each ROI registry key.
  - Images are downscaled and preloaded in-memory for fast image/ROI switching.
- `[helper.results]`: interactive result reader for scalar analysis artifacts.
  - `data`: selector key(s) resolved from top-level `[data.*]` registry.
  - `mode`: result mode folder name under `<results>/` (for example `rescaled_mass`).
  - `format`: `npz`/`csv` or format registry key resolving to `npz`/`csv`.
  - `cmap` (optional): `matplotlib.<name>`, or the colours of a calibrated colour path, `color_path.<embedding_id>[.<label>]` (default label: the embedding's `reference_label`).
  - `roi` (optional): ROI key/list from top-level `[roi.*]`; omitted means full image.

Shorthand is supported for ROI Viewer:
```toml
[helper]
data = ["analysis_imgs"]
```

### Segmentation contour options
For each segmentation entry, the following contour styling keys are supported:
- `mode`
- `thresholds`
- `color`
- `alpha`
- `linewidth`

Optional contour-value labels:
- `show_values` (bool, default `false`)
- `value_color` (`[r,g,b]`, default = contour `color`)
- `value_size` (float font scale, default `0.5`)
- `value_alpha` (float in `[0, 1]`, default `1.0`)
- `value_density` (float, default `0.35`)
- `value_min_distance_px` (float, default `40.0`)
- `value_max_per_contour` (int, default `3`)
- `value_format` (string format, default `"{:.2f}"`)

Supported segmentation `mode` values:
- `saturation_g`
- `concentration_aq`
- `mass` (backward-compatible alias for total mass)
- `mass_g`
- `mass_aq`
- `rescaled_mass`
- `rescaled_mass_g`
- `rescaled_mass_aq`
- `rescaled_saturation_g`
- `rescaled_concentration_aq`

The value-label keys can be provided directly in the segmentation section or nested in
`[analysis.segmentation.values]` (or `[analysis.segmentation.<name>.values]` for
multiple segmentations).

### Thresholding options
Use `[analysis.thresholding]` (only under `[analysis]`) to threshold selected scalar
analysis outputs. Supported `modes`:
- `concentration_aq`
- `saturation_g`
- `mass_total`
- `mass_g`
- `mass_aq`
- `color.<id>` (named entry from top-level `[color.path.*]`, `[color.range.*]`, `[color.channel.*]`)
- `rescaled_mass`
- `rescaled_mass_g`
- `rescaled_mass_aq`
- `rescaled_saturation_g`
- `rescaled_concentration_aq`

Supported keys:
- `formats` (list of output formats: `["jpg", "npz"]`)
- `filter_background` (bool, default `false`): overlays on a copy of the image with each
  color channel stretched from its minimum and maximum to the full range (display only;
  masks and extents use the original image)
- `[analysis.thresholding.layers.<name>]` (one mask layer per entry):
  - `mode` (legacy mass modes, rescaled modes, `color.<id>`)
  - `threshold_min` (float)
  - `threshold_max` (float)
  - `label` (string)
  - `fill` (`[r,g,b]`)
  - `stroke` (`[r,g,b]`)
  - `fill_alpha` (float in `[0, 1]`)
  - `stroke_width` (int `>= 0`)
- `[analysis.thresholding.legend]` (compact text-box style keys aligned with
  `[video.overlay]`):
  - `show`
  - `font_scale`
  - `thickness`
  - `line_spacing`
  - `position`
  - `text_color`
  - `box_enabled`
  - `box_color`
  - `box_alpha`
  - `box_padding`

Notes:
- JPG and NPZ outputs are stored in separate subfolders: `<results>/thresholding/jpg/` and
  `<results>/thresholding/npz/` (fixed results layout; there is no `folder` key).
- JPG outputs are source-image overlays using each layer’s `fill` and `stroke` styling.
- Legacy `modes` + `thresholds` is still accepted and mapped to default layers.

## Color embedding registry
Define reusable color embeddings in one registry:

```toml
[color.channel.my_channel]
mode = "absolute" # or "relative"
basis = "global"  # labels/facies for channel are not implemented
color_space = "RGB" # one of RGB, BGR, HSV, HLS, LAB
channel = "r"       # channel name depends on color_space; case-insensitive
```

```toml
[color.range.custom_range]
mode = "absolute" # or "relative"
basis = "global"  # labels/facies for range are not implemented
color_space = "HSV" # one of RGB, BGR, HSV, HLS, LAB
range = [[0.2, 0.4], [0.5, "none"], [0.8, "none"]]
```

```toml
[color.path.my_color_path]
mode = "relative" # or "absolute"
basis = "labels"  # or "facies" (global is not implemented for path)
baseline = "baseline_imgs"
data = "calibration_imgs"
num_segments = 1
ignore_labels = [0, 1]
resolution = 51
threshold_baseline = 0.0
threshold_calibration = 1e-3
reference_label = 3
rois = ["main_roi"]
ignore_baseline_spectrum = "expanded" # none | baseline | expanded
histogram_weighting = "threshold"
calibration_mode = "auto" # auto | manual (legacy alias: mode_calibration)
```

- `range` must contain exactly 3 channel bounds.
- Each channel bound is `[min, max]`.
- Use `"none"` for open bounds.
- Hue wrap-around is supported in HSV/HLS by using `min > max`.
### Expert-knowledge options
Use the top-level `[expert_knowledge]` section to constrain where selected
scalar products may be non-zero. It is not nested under `[analysis]` since it
also governs calibration.

Supported keys (all lists of ROI registry keys, any ROI shape):
- `saturation_g`: positive constraint - only trust `saturation_g` inside
  the union of these ROIs.
- `concentration_aq`: positive constraint - only trust `concentration_aq`
  inside the union of these ROIs.
- `no_saturation_g`: negative constraint - always zero `saturation_g`
  inside the union of these ROIs.
- `no_concentration_aq`: negative constraint - always zero
  `concentration_aq` inside the union of these ROIs.

Any list left empty (the default) applies no constraint for that field. A
single named ROI may appear in both a positive and a negative list; where
a positive and a negative ROI overlap, the negative rule wins. See
`roi-reference.md` for the `shape` options (`box`/`polygon`/`label`/
`facies`) each referenced ROI may take.

Example:
```toml
[expert_knowledge]
saturation_g = ["roi_key_1", "roi_key_2"]
concentration_aq = ["roi_key_3"]
no_saturation_g = ["sand_layer"]
no_concentration_aq = []
```

Notes:
- Both lists default to empty.
- Empty lists are a strict no-op (analysis behavior is unchanged).
- If provided, values outside the union of the configured ROIs are set to zero.

Bounds restrict the range of the values of `concentration_aq` and
`saturation_g`, one table per field under `[expert_knowledge.bounds]`:
- `lower`: smaller values are raised to it (default `0.0`; `"none"` for no
  bound).
- `upper`: larger values are lowered to it (default: no bound).
- At least one of the two is a number.
- A present table bounds its field; an empty table means `[0, no bound]`,
  e.g. to remove negative concentrations. An optional `active` list, as for
  the corrections, restricts this to the fields listed.
- Bounds act after the flash (and thus after any restoration of the signal),
  before the ROI constraints, so zeroed regions stay zero.

Example:
```toml
[expert_knowledge.bounds.concentration_aq]   # [0, no bound]

[expert_knowledge.bounds.saturation_g]
upper = 1.0
```

## Notes on legacy vs current naming
- Current rig section is `[rig]`.
- Curvature settings are part of `[corrections.curvature.*]`. The crop section holds
  only the four corners; the physical size (and the aspect ratio of the cropped image)
  is `[rig]` width/height. Width/height left in the crop section must equal `[rig]`,
  otherwise the rig setup stops with an error; `in_meters` is obsolete.
- Prefer data/ROI registries for reusable definitions.

For practical examples, see:
- [Image selection](./image-selection.md)
- [ROI reference](./roi-reference.md)
- [Corrections](./corrections.md)

## Video utility section

Use `[video]` to assemble protocol-time ordered media from stored analysis images.

- `[video.output]`: `formats` (`mp4`, `gif`), `fps`, optional `resolution`, `filename`, `codec`, `quality`
- `[video.overlay]`: elapsed-time/note toggles and text-box styling (`font_scale`, colors, position, alpha, padding, etc.)
- `[video.source]` (required): source folder and scanning behavior (`folder`, `extensions`, `pattern`, `recursive`)

Generated media files are saved to `<results>/videos/`.
