# Preprocessing Workflow

Module: `darsia.presets.workflows.user_interface_preprocessing`

Runs ahead of, and independently from, the main [Setup workflow](./workflow-setup.md)
(depth map, segmentation, facies, rig).

## Main flags
- `--all` (protocol; excludes crop correction, which is always interactive and
  opt-in)
- `--protocol`
- `--experiment-start` (the last step of `--protocol`, on its own)
- `--crop`
- `--force` (for protocol overwrite)
- `--show`

## Purpose
- Generate the imaging protocol CSV files, and an empty injection-protocol
  template if `injection_mode = "Load from CSV"` and the file does not exist yet
- Store the start of the experiment, from which relative times count, in
  `<results>/setup/protocols/experiment.json`, by the rule `[protocols].experiment_start`
  (default: the date of the baseline image), with the rule (`defined_by`); always
  rewritten, and read by the analyses
- Store the injection protocol the analyses use in
  `<results>/setup/protocols/injection.csv`: a single row in time since the start,
  from time zero to the last image (`injection_mode = "constant"`), or the user's
  table as given (`"Load from CSV"`, input only; a sheet as CSV, with its time cells
  in the format of their header); its start and end, dated or since the start of the
  experiment as their headers name, are converted when the analyses load it; none
  with `"none"`; always rewritten, also by `--experiment-start`
- Store the pressure/temperature protocol the analyses use in
  `<results>/setup/protocols/pressure_temperature.csv`: a single row at time zero
  from the constant values in `[protocols]`, or the user's table as given (input
  only; a sheet as CSV, with its time cells in the format of their header); its
  times, dated or since the start of the experiment as its time column names, are
  converted when the analyses load it; always rewritten
- Once the protocol setup has run, store the start again with `--experiment-start`
  after changing the rule or its inputs: it only reads the protocol files, so it
  needs no `--force`. The analyses warn in the log when the stored start no longer
  follows the config, and keep using it
- Interactively set up crop correction (`[corrections.curvature]`)

## Typical command
```bash
python -m darsia.presets.workflows.user_interface_preprocessing --all --config /abs/path/common.toml /abs/path/run.toml
```

See [config reference](./config-reference.md).
