# Setup Workflow

Module: `darsia.presets.workflows.user_interface_setup`

Preprocessing (protocols, crop correction) is a separate,
earlier step — see [Preprocessing workflow](./workflow-preprocessing.md).

## Main flags
- `--all`
- `--depth`
- `--segmentation`
- `--facies`
- `--rig`
- `--force`
- `--delete`
- `--show`

## Purpose
- Build the depth map (a constant depth, or measurements interpolated onto the rig)
- Generate/validate labels and facies mapping
- Setup rig and correction pipeline artifacts

## Typical command
```bash
python -m darsia.presets.workflows.user_interface_setup --all --config /abs/path/common.toml /abs/path/run.toml
```

See [config reference](./config-reference.md).
