"""Abstract experiment class."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from bisect import bisect_left
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import darsia
from darsia.presets.workflows.config.fluidflower_config import FluidFlowerConfig
from darsia.presets.workflows.config.time_data import TimeWindow
from darsia.presets.workflows.results_folder import (
    INJECTION,
    PRESSURE_TEMPERATURE,
    experiment_json,
    protocol_csv,
)
from darsia.presets.workflows.setup.setup_protocols import experiment_start_by_rule

logger = logging.getLogger(__name__)


def _check_stored_start(
    config: FluidFlowerConfig, start: datetime, defined_by: str
) -> None:
    """Warn if the stored start of the experiment no longer follows the config.

    The start is worked out again by the rule of the config
    (`experiment_start_by_rule`) and compared with the stored start and its rule;
    a difference, or a check that cannot run, is logged as a warning. The stored
    start stays in use.

    Notes
    -----
    A stored start that no longer follows the config shifts every relative time
    without an error, for instance after a results folder is copied from another
    experiment.
    """
    stored = f"{start} ({defined_by})"
    fix = (
        "Relative times count from the stored start; store it again with "
        "user_interface_preprocessing --experiment-start."
    )
    try:
        expected, rule = experiment_start_by_rule(config)
    except Exception as error:
        logger.warning(
            "The stored start of the experiment, %s, could not be checked against "
            "the config: %s %s",
            stored,
            error,
            fix,
        )
        return
    if (expected, rule) != (start, defined_by):
        logger.warning(
            "The stored start of the experiment, %s, differs from the start by the "
            "config, %s (%s): the config, the protocols or the results folder "
            "changed since the protocol setup. %s",
            stored,
            expected,
            rule,
            fix,
        )


# TODO rm.
class Experiment(ABC):
    """Abstract base for an experiment exposing thermodynamic state."""

    @property
    @abstractmethod
    def atmospheric_pressure(self): ...

    @property
    @abstractmethod
    def temperature(self): ...

    @property
    @abstractmethod
    def injection_start(self): ...

    @property
    @abstractmethod
    def injection_end(self): ...

    def hours_since_start(self, date: datetime) -> float:
        """Hours since start of the experiment."""
        return (date - self.injection_start).total_seconds() / 3600


class ProtocolledExperiment:
    """An experiment described by its start and its imaging, injection and PT
    protocol files.

    Relative times count from the start: the pressure/temperature protocol, the
    selection of images by time (`[[data_interval]]`) and the time of the images read.

    Parameters
    ----------
    data : list[Path]
        Pool of data paths.
    imaging_protocol : Path | tuple[Path, str] | dict
        Imaging protocol, or one per folder.
    start : datetime
        Start of the experiment, as stored by the protocol setup (`experiment_json`).
    injection_protocol : Path | tuple[Path, str], optional
        Injection protocol; None for an experiment without injection.
    pressure_temperature_protocol : Path | tuple[Path, str], optional
        Pressure-temperature protocol as stored by the protocol setup.
    blacklist_protocol : Path | tuple[Path, str] | dict, optional
        Images to leave out, or one list per folder.
    """

    def __init__(
        self,
        data: list[Path],
        imaging_protocol: Path | tuple[Path, str] | dict[Path, Path | tuple[Path, str]],
        start: datetime,
        injection_protocol: Optional[Path | tuple[Path, str]] = None,
        pressure_temperature_protocol: Optional[Path | tuple[Path, str]] = None,
        blacklist_protocol: Optional[
            Path | tuple[Path, str] | dict[Path, Path | tuple[Path, str]]
        ] = None,
    ):
        self.data = data
        """Pool of data paths."""
        if isinstance(imaging_protocol, dict):
            blacklist_map = (
                blacklist_protocol if isinstance(blacklist_protocol, dict) else {}
            )
            self.imaging_protocol = None
            self.imaging_protocols = {
                Path(folder): darsia.ImagingProtocol(
                    protocol, start, blacklist=blacklist_map.get(Path(folder))
                )
                for folder, protocol in imaging_protocol.items()
            }
            self._resolved_protocol_folders = sorted(
                [
                    (folder.resolve(), protocol)
                    for folder, protocol in self.imaging_protocols.items()
                ],
                key=lambda item: len(item[0].parts),
                reverse=True,
            )
        else:
            single_blacklist = (
                None if isinstance(blacklist_protocol, dict) else blacklist_protocol
            )
            self.imaging_protocol = darsia.ImagingProtocol(
                imaging_protocol, start, blacklist=single_blacklist
            )
            self.imaging_protocols = None
            self._resolved_protocol_folders = []
        """Imaging protocol(s)."""
        self.experiment_start = start
        """Start of the experiment; relative times count from it."""
        self.injection_protocol: darsia.InjectionProtocol | None = (
            None
            if injection_protocol is None
            else darsia.InjectionProtocol(injection_protocol, start)
        )
        """Injection protocol; None for an experiment without injection."""
        self.pressure_temperature_protocol = darsia.PressureTemperatureProtocol(
            pressure_temperature_protocol, start
        )
        """Pressure and temperature protocol, in seconds since the start."""

        self._path_protocol_cache: dict[Path, darsia.ImagingProtocol] = {}
        self._parent_protocol_cache: dict[Path, darsia.ImagingProtocol] = {}
        self._available_timeline_cache: dict[
            tuple[tuple[Path, ...], tuple[int, ...]],
            tuple[list[float], list[Path], list[int]],
        ] = {}
        if self.imaging_protocol is not None:
            self._timeline_cache_token = (id(self.imaging_protocol),)
        else:
            assert self.imaging_protocols is not None
            self._timeline_cache_token = tuple(
                id(protocol) for _, protocol in self.imaging_protocols.items()
            )

    @classmethod
    def init_from_config(cls, config: FluidFlowerConfig):
        assert config.data is not None
        assert config.protocols is not None
        if len(config.data.folders) > 1 and not isinstance(
            config.protocols.imaging, dict
        ):
            raise ValueError(
                "Multiple [data].folders require [protocols].imaging to be a per-folder table."
            )
        # The start and the protocols as stored by the protocol setup, not the inputs
        # in [protocols]
        start_file = experiment_json(config.data.results)
        pressure_temperature = protocol_csv(config.data.results, PRESSURE_TEMPERATURE)
        injection = (
            None
            if config.protocols.injection_mode == "none"
            else protocol_csv(config.data.results, INJECTION)
        )
        for stored in (start_file, pressure_temperature, injection):
            if stored is None:
                continue
            if not stored.exists():
                raise FileNotFoundError(
                    f"No {stored.name} at {stored.parent}: run the protocol setup "
                    "(user_interface_preprocessing --protocol)."
                )
        stored_start = json.loads(start_file.read_text(encoding="utf-8"))
        start = datetime.fromisoformat(stored_start["start"])
        defined_by = stored_start["defined_by"]
        logger.info("Start of the experiment: %s (%s).", start, defined_by)
        experiment = cls(
            data=config.data.data,
            imaging_protocol=config.protocols.imaging,
            start=start,
            injection_protocol=injection,
            pressure_temperature_protocol=pressure_temperature,
            blacklist_protocol=config.protocols.blacklist,
        )
        _check_stored_start(config, start, defined_by)
        return experiment

    def find_images_for_paths(self, paths: list[Path]) -> list[Path]:
        """Find image paths for given paths.

        Parameters
        ----------
        paths : list[Path]
            Paths to search for.

        Returns
        -------
        list[Path]
            Image paths found for the given paths, without the blacklisted ones.
        """
        available_paths = [path for path in paths if not self.is_blacklisted(path)]
        num_skipped = len(paths) - len(available_paths)
        if num_skipped > 0:
            logger.info("Skipping %d blacklisted paths.", num_skipped)
        return available_paths

    def find_images_for_time_windows(
        self,
        windows: list[TimeWindow],
        data: list[Path] | None = None,
    ) -> list[Path]:
        """Find image paths for given time windows since start of the experiment.

        Parameters
        ----------
        windows : list[TimeWindow]
            Time windows to search for.
        data : list[Path], optional
            Pool of data paths to search in. If None,
            uses the experiment's data pool.
        """
        source_paths = data or self.data

        available_seconds, available_paths, _ = self._available_timeline(source_paths)

        if not available_paths:
            raise ValueError("No available images found in the specified paths.")

        # Find selected paths within the time interval.
        selected_paths: list[Path] = []
        for window in windows:
            start_in_seconds = window.start_hours * 3600
            end_in_seconds = window.end_hours * 3600
            selected_paths.extend(
                p
                for (sec, p) in zip(available_seconds, available_paths)
                if start_in_seconds <= sec <= end_in_seconds
            )

        # Remove duplicates and sort by time.
        selected_paths = list(dict.fromkeys(selected_paths))
        selected_paths.sort(key=self.get_time)

        return selected_paths

    def find_images_for_times(
        self,
        times: float | list[float],
        tol: float | None = None,
        data: list[Path] | None = None,
    ) -> list[Path]:
        """Find image paths for given times since start of the experiment.

        Parameters
        ----------
        times : list[float]
            Times since start in hours.
        tol : float | None, optional
            Maximum allowed absolute time distance in
            seconds between requested and matched image times. Inclusive when
            provided.
        data : list[Path], optional
            Pool of data paths to search in. If None,
            uses the experiment's data pool.
        """
        times_is_list = isinstance(times, list)
        if not times_is_list:
            times = [times]
        source_paths = data or self.data

        available_seconds, available_paths, available_indices = (
            self._available_timeline(source_paths)
        )

        if not available_paths:
            raise ValueError("No available images found in the specified paths.")

        requested_seconds = [3600 * t for t in times]
        selected_paths: list[Path] = []
        for requested in requested_seconds:
            min_index = self._closest_index(
                available_seconds, available_indices, requested
            )
            min_distance = abs(available_seconds[min_index] - requested)
            if tol is None or min_distance <= tol:
                selected_paths.append(available_paths[min_index])
        paths = list(dict.fromkeys(selected_paths))
        if times_is_list:
            return paths
        else:
            return paths[0] if paths else None

    def get_time(self, path: Path) -> float:
        """Time of an image in seconds since the start, from its imaging protocol.

        Parameters
        ----------
        path : Path
            Path to the image file.

        Returns
        -------
        float
            Seconds since the start of the experiment.

        Raises
        ------
        ValueError
            If no imaging protocol lists the image.

        Notes
        -----
        TODO (central time module): the conversion between dates and times since the
        start may move to the central time module.
        """
        return self._protocol_for_path(path).get_time(path)

    def get_datetime(self, path: Path) -> datetime:
        """Date of an image, in the direction of its imaging protocol.

        A dated table gives the date of the image as in the table; its dates are
        primary. A table of times since the start gives the start plus the time.

        Parameters
        ----------
        path : Path
            Path to the image file.

        Returns
        -------
        datetime
            Date of the image.

        Raises
        ------
        ValueError
            If no imaging protocol lists the image.

        Notes
        -----
        TODO (central time module): the conversion between dates and times since the
        start may move to the central time module.
        """
        protocol = self._protocol_for_path(path)
        if protocol.dated:
            return protocol.get_datetime(path)
        return self.experiment_start + timedelta(seconds=protocol.get_time(path))

    def is_blacklisted(self, path: Path) -> bool:
        """Check blacklist state for a path using the matching imaging protocol."""
        return self._protocol_for_path(path).is_blacklisted(path)

    def _protocol_for_path(self, path: Path) -> darsia.ImagingProtocol:
        if self.imaging_protocol is not None:
            return self.imaging_protocol

        # NOTE: The correct way would be to use:
        # resolved_path = path.resolve()
        # However, this can be very expensive for large datasets.
        # We take the risk, and use:
        resolved_path = path
        resolved_parent = resolved_path.parent
        parent_cached = self._parent_protocol_cache.get(resolved_parent)
        if parent_cached is not None:
            return parent_cached

        cached = self._path_protocol_cache.get(resolved_path)
        if cached is not None:
            self._parent_protocol_cache[resolved_parent] = cached
            return cached

        for resolved_folder, protocol in self._resolved_protocol_folders:
            try:
                resolved_path.relative_to(resolved_folder)
                self._path_protocol_cache[resolved_path] = protocol
                self._parent_protocol_cache[resolved_parent] = protocol
                return protocol
            except ValueError:
                continue
        raise ValueError(f"No imaging protocol configured for image path: {path}")

    # NOTE: The followoing method vectorizes the above logic. Kept for future reference.

    # def _protocol_for_paths(self, paths: list[Path]) -> list[darsia.ImagingProtocol]:
    #     if self.imaging_protocol is not None:
    #         # The single-protocol case.
    #         protocols = [self.imaging_protocol] * len(paths)
    #     else:
    #         # The multi-protocol case.
    #         parents = [path.parent for path in paths]
    #         protocol_map = {
    #             folder: protocol for folder, protocol in self._resolved_protocol_folders
    #         }
    #         protocols = [protocol_map.get(parent_id, None) for parent_id in parents]
    #     return protocols

    def iter_available(self, paths: list[Path]) -> list[tuple[int, Path, float]]:
        """The images listed by their imaging protocols and not blacklisted, with
        their index in `paths` and their time in seconds since the start."""
        available: list[tuple[int, Path, float]] = []
        for idx, path in enumerate(paths):
            try:
                protocol = self._protocol_for_path(path)
                if protocol.is_blacklisted(path):
                    continue
                time = protocol.get_time(path)
            except ValueError:
                continue
            available.append((idx, path, time))
        return available

    def _available_timeline(
        self, paths: list[Path]
    ) -> tuple[list[float], list[Path], list[int]]:
        cache_key = (tuple(paths), self._timeline_cache_token)
        cached = self._available_timeline_cache.get(cache_key)
        if cached is not None:
            return cached

        timeline_rows = sorted(
            [(time, path, idx) for idx, path, time in self.iter_available(paths)],
            key=lambda row: (row[0], row[2]),
        )
        seconds = [row[0] for row in timeline_rows]
        available_paths = [row[1] for row in timeline_rows]
        available_indices = [row[2] for row in timeline_rows]
        result = (seconds, available_paths, available_indices)
        self._available_timeline_cache[cache_key] = result
        return result

    @staticmethod
    def _closest_index(
        sorted_values: list[float], source_indices: list[int], target: float
    ) -> int:
        pos = bisect_left(sorted_values, target)
        if pos <= 0:
            return 0
        if pos >= len(sorted_values):
            return len(sorted_values) - 1
        left = pos - 1
        right = pos
        left_distance = abs(sorted_values[left] - target)
        right_distance = abs(sorted_values[right] - target)
        if left_distance < right_distance:
            return left
        if right_distance < left_distance:
            return right
        return left if source_indices[left] <= source_indices[right] else right
