"""Sobol / elementary-effects sampling on the multispecies parameter schema."""

import sys
from pathlib import Path

import h5py
import numpy as np

from src.methods.sobol_computation import split_sampled_parameters

REPO = Path(__file__).resolve().parents[1]


def test_only_varying_numeric_fields_are_sampled():
    ranges, fixed = split_sampled_parameters({
        "V_plasma": np.array([150.0, 1000.0]),
        "T_i": np.array([14.0]),
        "injection_mode_T": np.array(["auto"]),
        "enable_plasma_channel_He3": np.array([False]),
        "tau_ifc_T": np.array([3600.0, 7200.0, 14400.0]),
    })
    assert ranges == {"V_plasma": (150.0, 1000.0), "tau_ifc_T": (3600.0, 14400.0)}
    assert fixed == {"T_i": 14.0, "injection_mode_T": "auto", "enable_plasma_channel_He3": False}


def _run(tmp_path, monkeypatch, method_lines):
    import importlib

    import src.main as mainmod

    config = tmp_path / "config.yaml"
    config.write_text("analysis_type: dd_startup_tseeded\n" + method_lines
                      + f"vector_length: 50\nmax_simulation_time: 315360000\nn_jobs: 1\noutput_dir: {tmp_path / 'out'}\n"
                      "output_metrics:\n  - t_startup\n  - unrealized_profits\nverbose: false\n")
    importlib.reload(mainmod)
    monkeypatch.setattr(sys, "argv", ["ddstartup", str(REPO / "tests" / "fixtures" / "params_main_test.yaml"), str(config)])
    assert mainmod.main() == 0
    files = list((tmp_path / "out").glob("**/*.h5"))
    assert files
    return files[0]


def test_sobol_runs_on_the_multispecies_schema(tmp_path, monkeypatch):
    """The fixture has string and boolean species fields; sampling them crashed the method."""
    path = _run(tmp_path, monkeypatch, "method: sobol\nn_samples: 2\nseed: 1\n")
    with h5py.File(path, "r") as f:
        names = [n.decode() for n in f["parameter_names"][:]]
    assert names == ["V_plasma"]


def test_elementary_effects_runs_on_the_multispecies_schema(tmp_path, monkeypatch):
    path = _run(tmp_path, monkeypatch, "method: elementary_effects\nnum_trajectories: 1\np_levels: 4\n")
    assert path.stat().st_size > 0
