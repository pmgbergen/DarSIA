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
- Generate imaging/injection protocol CSV templates (no injection protocol with
  `injection_mode = "none"`)
- Store the start of the experiment, from which relative times count, in
  `<results>/setup/protocols/experiment.json`, by the rule `[protocols].experiment_start`
  (default: the date of the baseline image), with the rule (`defined_by`); always
  rewritten, and read by the analyses
- Store the pressure/temperature protocol the analyses use in
  `<results>/setup/protocols/pressure_temperature.csv`, from the constant values in
  `[protocols]` or from the user's file (input only); always rewritten
- Once the protocol setup has run, store the start again with `--experiment-start`
  after changing the rule or its inputs: it only reads the protocol files, so it
  needs no `--force`
- Interactively set up crop correction (`[corrections.curvature]`)

## Typical command
```bash
python -m darsia.presets.workflows.user_interface_preprocessing --all --config /abs/path/common.toml /abs/path/run.toml
```

See [config reference](./config-reference.md).
