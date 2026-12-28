"""The thermodynamic state, constant or following a protocol, of the fluid model."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import darsia
from darsia.presets.workflows.heterogeneous_color_to_mass_analysis import (
    HeterogeneousColorToMassAnalysis,
)

START = datetime(2026, 1, 1, 12, 0, 0)
"""Date of the first row of the protocols."""


def _protocol(tmp_path: Path, rows: int) -> darsia.PressureTemperatureProtocol:
    """Protocol of one or two rows: (1 bar, 20 C), then (1.2 bar, 30 C) 2 h later."""
    dates = [START, START + timedelta(hours=2)][:rows]
    path = tmp_path / "pt.csv"
    pd.DataFrame(
        {
            "datetime": [date.isoformat() for date in dates],
            "pressure_bar": [1.0, 1.2][:rows],
            "temperature_celsius": [20.0, 30.0][:rows],
            "pressure_gradient_bar": [0.01] * rows,
            "temperature_gradient_celsius": [0.2] * rows,
        }
    ).to_csv(path, index=False)
    return darsia.PressureTemperatureProtocol(path)


def _baseline() -> darsia.ScalarImage:
    return darsia.ScalarImage(np.zeros((8, 6)), dimensions=[1.0, 1.0])


def test_constant_state_is_the_same_for_every_date() -> None:
    state = darsia.ConstantThermodynamicState(pressure=1.5, temperature=25.0)
    assert state.is_constant
    assert state.key == (1.5, 25.0, 0.0, 0.0)
    for date in [None, START, START + timedelta(days=100)]:
        state.update(date)
        assert state.key == (1.5, 25.0, 0.0, 0.0)

    with_gradients = darsia.ConstantThermodynamicState(
        pressure=1.5, temperature=25.0, pressure_gradient=0.1, temperature_gradient=3.0
    )
    assert with_gradients.key == (1.5, 25.0, 0.1, 3.0)


def test_protocolled_state_follows_the_protocol(tmp_path: Path) -> None:
    state = darsia.ProtocolledThermodynamicState(_protocol(tmp_path, rows=2), START)
    assert not state.is_constant
    assert state.key == (1.0, 20.0, 0.01, 0.2)

    state.update(START + timedelta(hours=1))
    assert state.key == pytest.approx((1.1, 25.0, 0.01, 0.2))

    with pytest.raises(ValueError, match="no date"):
        state.update()
    with pytest.raises(ValueError, match="no date"):
        darsia.ProtocolledThermodynamicState(_protocol(tmp_path, rows=2))


def test_protocolled_state_of_a_constant_protocol_needs_no_date(
    tmp_path: Path,
) -> None:
    state = darsia.ProtocolledThermodynamicState(_protocol(tmp_path, rows=1))
    assert state.is_constant
    state.update()
    assert state.key == (1.0, 20.0, 0.01, 0.2)


def test_fluid_model_updates_only_for_a_changed_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fluid_model = darsia.FluidMassAnalysis(
        _baseline(),
        darsia.ProtocolledThermodynamicState(_protocol(tmp_path, rows=2), START),
        system=darsia.FluidSystem.two_phase(),
    )
    evaluations: list[tuple] = []
    setup_state = darsia.FluidMassAnalysis.setup_state

    def counted(model: darsia.FluidMassAnalysis) -> None:
        evaluations.append(model.state.key)
        setup_state(model)

    monkeypatch.setattr(darsia.FluidMassAnalysis, "setup_state", counted)
    density_gas = fluid_model.density_gas.copy()

    fluid_model.update(START)  # unchanged state
    assert evaluations == []
    fluid_model.update(START + timedelta(hours=2))
    assert evaluations == [(1.2, 30.0, 0.01, 0.2)]
    assert not np.allclose(fluid_model.density_gas, density_gas)


def test_fluid_model_copies_on_other_grids_share_the_state() -> None:
    state = darsia.ConstantThermodynamicState(pressure=1.2, temperature=22.0)
    fluid_model = darsia.FluidMassAnalysis(_baseline(), state)
    coarse = fluid_model.on_grid(
        darsia.ScalarImage(np.zeros((4, 3)), dimensions=[1.0, 1.0])
    )
    assert coarse.state is state


def test_fluid_model_with_a_constant_state_in_a_script() -> None:
    """Script use: a constant state, no protocol, no date."""
    default = darsia.FluidMassAnalysis(
        _baseline(), system=darsia.FluidSystem.two_phase()
    )
    assert default.state.key == (1.010, 20.0, 0.0, 0.0)

    fluid_model = darsia.FluidMassAnalysis(
        _baseline(),
        darsia.ConstantThermodynamicState(pressure=1.010, temperature=20.0),
        system=darsia.FluidSystem.two_phase(),
    )
    fluid_model.update()
    assert np.array_equal(fluid_model.density_gas, default.density_gas)
    assert np.array_equal(fluid_model.aqueous_capacity, default.aqueous_capacity)


def test_image_analysis_updates_its_fluid_model(tmp_path: Path) -> None:
    fluid_model = darsia.FluidMassAnalysis(
        _baseline(),
        darsia.ProtocolledThermodynamicState(_protocol(tmp_path, rows=2), START),
    )
    analysis = type("Analysis", (), {"fluid_model": fluid_model})()

    HeterogeneousColorToMassAnalysis.update_state(analysis, START + timedelta(hours=1))
    assert fluid_model.state.key == pytest.approx((1.1, 25.0, 0.01, 0.2))
    # An image without a date, while the state changes over time
    with pytest.raises(ValueError, match="no date"):
        HeterogeneousColorToMassAnalysis.update_state(analysis, None)
