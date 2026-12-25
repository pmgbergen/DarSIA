"""CLI entrypoint for preprocessing steps: protocols, the start of the experiment, crop
correction.

These run ahead of, and independently from, the main setup routines (depth
map, segmentation, facies, rig) covered by ``user_interface_setup``.

Usage (for more information run with --help):
    python user_interface_preprocessing.py --all

Advanced usage (activate specific steps):
    python user_interface_preprocessing.py --protocol
    python user_interface_preprocessing.py --experiment-start
    python user_interface_preprocessing.py --crop

"""

import argparse
import logging
import sys

from darsia.presets.workflows.setup.setup_crop import setup_crop_correction
from darsia.presets.workflows.setup.setup_protocols import (
    setup_experiment_start,
    setup_imaging_protocol,
)

# Set logging level
logger = logging.getLogger(__name__)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)


def build_parser_for_preprocessing():
    parser = argparse.ArgumentParser(description="Preprocessing run.")
    parser.add_argument(
        "--config",
        type=str,
        nargs="+",
        required=True,
        help="Path(s) to config file(s). Multiple files can be specified.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help=(
            "Activate protocol setup. Excludes crop correction, which is always "
            "interactive and opt-in via --crop."
        ),
    )
    parser.add_argument(
        "--protocol",
        action="store_true",
        help="Generate imaging/injection/pressure-temperature protocol CSV files.",
    )
    parser.add_argument(
        "--experiment-start",
        action="store_true",
        help=(
            "Store the start of the experiment, and the injection protocol, again "
            "from the protocol files as they are (no --force needed). Also run by "
            "--protocol."
        ),
    )
    parser.add_argument(
        "--crop",
        action="store_true",
        help="Activate interactive setup of crop correction.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force overwrite when generating protocol files.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show intermediate results.",
    )
    return parser


def preset_preprocessing():
    parser = build_parser_for_preprocessing()
    args = parser.parse_args()

    if args.all or args.protocol:
        print("Running protocol setup...", flush=True)
        setup_imaging_protocol(args.config, force=args.force, show=args.show)
    elif args.experiment_start:
        print("Storing the start of the experiment...", flush=True)
        setup_experiment_start(args.config)
    if args.crop:
        print("Running crop correction setup...", flush=True)
        setup_crop_correction(args.config, show=args.show)


if __name__ == "__main__":
    preset_preprocessing()
