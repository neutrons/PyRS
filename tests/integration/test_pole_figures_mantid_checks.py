"""
Cross-checks against Mantid's own code. Opt-in: skipped where Mantid cannot be imported.

With the reference mount conventions (incident beam from +vy), the HB-2B cradle is Mantid's Eulerian cradle:
SetGoniometer axes omega (0, 1, 0), chi (0, 0, 1) and phi (0, 1, 0), in a lab with the beam along +z, +y up and the
arm in +x. A vector in Mantid's sample frame maps to (vx, vy, vz) by ``v @ MANTID_TO_SAMPLE``. Poles alone cannot fix
the sense of chi (a pole and its negative are one pole). The attenuation of the slab fixes it.

Checked here: the poles (SetGoniometer), the pole-figure angles (CreatePoleFigureTableWorkspace), the reflections and
their |F|^2 (CrystalStructure), and the attenuation in the gauge (MonteCarloAbsorption with the slab STL).
"""

import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pyrs.pole_figures.core.gauge import gauge_points, intensity_factor
from pyrs.pole_figures.core.geometry import Mount, MountConventions
from pyrs.pole_figures.core.neutron_xs import AVOGADRO, atomic_fractions, atomic_mass, scattering_table
from pyrs.pole_figures.core.phase import Phase, Site, presets
from tests.util.pole_figures_helpers import SLAB_CENTER_MM, slab_mesh

pytestmark = pytest.mark.integration
simpleapi = pytest.importorskip("mantid.simpleapi")
geometry = pytest.importorskip("mantid.geometry")
kernel = pytest.importorskip("mantid.kernel")

CONV = MountConventions(incident_from="+vy")
#: Mantid sample frame -> (vx, vy, vz): a proper rotation, fixed by the attenuation check below
MANTID_TO_SAMPLE = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
SETTINGS = [
    (112.06, 56.0),
    (105.11, 52.5),
    (57.43, 28.5),
    (90.0, 40.0),
]  # 2theta, omega (deg); the last has omega != theta
CRADLE = [(chi, phi) for chi in (0.0, 20.0, 45.0, 70.0, 90.0) for phi in (0.0, 30.0, 135.0, 250.0)]


def goniometer_workspace(
    *, omega: float, chi: float, phi: float, tth: float, unit: str, x: tuple[float, float]
) -> Any:
    """One detector at 2theta in the horizontal plane (+x side), the cradle at omega, chi, phi."""
    ws = simpleapi.CreateSampleWorkspace(NumBanks=1, BankPixelWidth=1, XUnit=unit, XMin=x[0], XMax=x[1],
                                         BinWidth=x[1] - x[0], OutputWorkspace="pf_mantid_check")  # fmt: skip
    simpleapi.EditInstrumentGeometry(Workspace=ws, PrimaryFlightPath=10.0, SpectrumIDs=[1], L2=[1.0], Polar=[tth],
                                     Azimuthal=[0.0])  # fmt: skip
    simpleapi.SetGoniometer(Workspace=ws, Axis0=f"{omega},0,1,0,1", Axis1=f"{chi},0,0,1,1", Axis2=f"{phi},0,1,0,1")
    return ws


def mantid_pole(*, omega: float, chi: float, phi: float, tth: float) -> np.ndarray:
    """Q in Mantid's sample frame for the arm at 2theta, mapped to (vx, vy, vz)."""
    ws = goniometer_workspace(omega=omega, chi=chi, phi=phi, tth=tth, unit="dSpacing", x=(1.0, 1.2))
    r = np.array(ws.run().getGoniometer().getR())
    t = np.radians(tth)
    q_lab = np.array([np.sin(t), 0.0, np.cos(t) - 1.0])
    return np.asarray((r.T @ q_lab) / np.linalg.norm(q_lab) @ MANTID_TO_SAMPLE, float)


@pytest.mark.parametrize(("tth", "omega"), SETTINGS)
def test_pole_matches_mantid_goniometer(tth: float, omega: float) -> None:
    # Arrange
    m = Mount(CONV, omega=omega, tth=tth)

    # Act
    ours = np.array([m.pole(chi, phi) for chi, phi in CRADLE])
    theirs = np.array([mantid_pole(omega=omega, chi=chi, phi=phi, tth=tth) for chi, phi in CRADLE])

    # Assert
    np.testing.assert_allclose(ours, theirs, atol=1e-12)


def test_pole_figure_angles_match_mantid_table() -> None:
    """CreatePoleFigureTableWorkspace: Alpha = atan2(z, x) and Beta = acos(y) of the pole turned to y >= 0."""
    # Arrange
    tth, omega = SETTINGS[0]
    m = Mount(CONV, omega=omega, tth=tth)

    # Act
    got, want = [], []
    for chi, phi in CRADLE:
        ws = goniometer_workspace(omega=omega, chi=chi, phi=phi, tth=tth, unit="dSpacing", x=(1.0, 1.2))
        table = simpleapi.CreatePoleFigureTableWorkspace(InputWorkspace=ws, OutputWorkspace="pf_mantid_table",
                                                         Chi2Threshold=0.0, PeakPositionThreshold=0.0,
                                                         ApplyScatteringPowerCorrection=False)  # fmt: skip
        got.append((table.column("Alpha")[0], table.column("Beta")[0]))
        v = m.pole(chi, phi) @ MANTID_TO_SAMPLE.T  # back to Mantid's sample frame
        v = -v if v[1] < 0 else v
        want.append((np.arctan2(v[2], v[0]), np.arccos(np.clip(v[1], -1.0, 1.0))))

    # Assert: alpha is an angle, so compare it on the circle
    g, w = np.array(got), np.array(want)
    np.testing.assert_allclose(np.angle(np.exp(1j * (g[:, 0] - w[:, 0]))), 0.0, atol=1e-9)
    np.testing.assert_allclose(g[:, 1], w[:, 1], atol=1e-9)


def _phase_cases() -> list[tuple[str, Phase, str, str]]:
    nacl = Phase(name="NaCl", space_group="Fm-3m", cell=(5.64, 5.64, 5.64, 90.0, 90.0, 90.0),
                 sites=(Site(element="Na", x=0.0, y=0.0, z=0.0), Site(element="Cl", x=0.5, y=0.5, z=0.5)),
                 composition={"Na": 39.3, "Cl": 60.7}, density_g_cm3=2.165)  # fmt: skip
    in718 = presets()["IN718 (fcc)"]
    a = in718.cell[0]
    atoms = "; ".join(f"{el} 0 0 0 {x:.12f} 0.0" for el, x in atomic_fractions(in718.composition).items())
    return [("NaCl", nacl, "5.64 5.64 5.64", "Na 0 0 0 1.0 0.0; Cl 0.5 0.5 0.5 1.0 0.0"),
            ("IN718", in718, f"{a} {a} {a}", atoms)]  # fmt: skip


@pytest.mark.parametrize(("name", "phase", "cell", "atoms"), _phase_cases(), ids=["NaCl", "IN718"])
def test_reflections_match_mantid_structure_factors(name: str, phase: Phase, cell: str, atoms: str) -> None:
    # Arrange: the average atom of IN718 is the mixed site of its atomic fractions
    structure = geometry.CrystalStructure(cell, "F m -3 m", atoms)
    generator = geometry.ReflectionGenerator(structure, geometry.ReflectionConditionFilter.StructureFactor)
    ours = phase.reflections(1.54)

    # Act
    hkls = [kernel.V3D(*r.hkl) for r in ours]
    f2 = np.array(generator.getFsSquared(hkls))
    families = {tuple(int(i) for i in v) for v in generator.getUniqueHKLs(min(r.d_A for r in ours) - 1e-6, 100.0)}

    # Assert
    np.testing.assert_allclose(f2, [r.f2 for r in ours], rtol=1e-9)
    assert families == {tuple(r.hkl) for r in ours}


def _write_stl(triangles: np.ndarray, path: Path) -> None:
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(triangles)))
        for t in triangles:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            f.write(struct.pack("<12fH", *(n / (np.linalg.norm(n) or 1.0)), *t[0], *t[1], *t[2], 0))


def _gauge_xml(*, tth: float, widths: tuple[float, float, float]) -> str:
    """The gauge parallelepiped in Mantid's lab (m): incident beam width x height, diffracted band width."""
    wi, hi, wd = widths
    up, ki = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    kf = np.array([np.sin(np.radians(tth)), 0.0, np.cos(np.radians(tth))])
    a = np.vstack([np.cross(up, ki), np.cross(up, kf) / np.linalg.norm(np.cross(up, kf)), up])
    corners = {"left-back-bottom": (-1, -1, -1), "left-front-bottom": (-1, 1, -1), "right-front-bottom": (1, 1, -1),
               "right-back-bottom": (1, -1, -1), "left-back-top": (-1, -1, 1), "left-front-top": (-1, 1, 1),
               "right-front-top": (1, 1, 1), "right-back-top": (1, -1, 1)}  # fmt: skip
    points = ""
    for name, (i, j, k) in corners.items():
        p = np.linalg.solve(a, [i * wi / 2, j * wd / 2, k * hi / 2]) / 1000.0
        points += f'<{name}-point x="{p[0]:.9f}" y="{p[1]:.9f}" z="{p[2]:.9f}"/>'
    return f'<hexahedron id="gauge">{points}</hexahedron>'


@pytest.mark.timeout(600)
@pytest.mark.parametrize(("chi", "phi"), [(30.0, 45.0), (60.0, 135.0), (85.0, 250.0)])
def test_attenuation_matches_mantid_monte_carlo(tmp_path: Path, chi: float, phi: float) -> None:
    """Mean exp(-mu L) over the gauge in the slab: MonteCarloAbsorption against intensity_factor (F / volume)."""
    # Arrange: IN718 with Mantid's absorption reference (1.7982 A) in both, so mu is the same number
    lam, (tth, omega), widths = 1.7213, SETTINGS[0], (4.0, 4.0, 3.0)
    phase, table = presets()["IN718 (fcc)"], scattering_table()
    fractions = atomic_fractions(phase.composition)
    n_a3 = phase.density_g_cm3 * AVOGADRO / sum(x * atomic_mass(e) for e, x in fractions.items()) * 1e-24
    sig_s = sum(x * table[e].scatt_xs_b for e, x in fractions.items())
    sig_a = sum(x * table[e].abs_xs_b for e, x in fractions.items())
    mu = n_a3 * (sig_s + sig_a * lam / 1.7982) * 0.1  # 1/mm
    mesh, center = slab_mesh(), np.asarray(SLAB_CENTER_MM, float)
    stl = tmp_path / "slab_in_mantid_frame.stl"
    _write_stl((mesh.triangles() - center) @ MANTID_TO_SAMPLE.T, stl)
    ws = goniometer_workspace(omega=omega, chi=chi, phi=phi, tth=tth, unit="Wavelength", x=(lam - 0.01, lam + 0.01))
    simpleapi.LoadSampleShape(InputWorkspace=ws, Filename=str(stl), Scale="mm", OutputWorkspace="pf_mantid_check")
    simpleapi.SetSampleMaterial(InputWorkspace="pf_mantid_check", ChemicalFormula="V", SampleNumberDensity=n_a3,
                                ScatteringXSection=sig_s, AttenuationXSection=sig_a, CoherentXSection=0.0,
                                IncoherentXSection=sig_s)  # fmt: skip
    simpleapi.DefineGaugeVolume(Workspace="pf_mantid_check", ShapeXML=_gauge_xml(tth=tth, widths=widths))
    m = Mount(CONV, omega=omega, tth=tth)
    points, volume = gauge_points(m, incident_width=widths[0], incident_height=widths[1], diffracted_width=widths[2],
                                  n_points=200_000)  # fmt: skip

    # Act
    out = simpleapi.MonteCarloAbsorption(InputWorkspace="pf_mantid_check", EventsPerPoint=100_000, SeedValue=7,
                                         NumberOfWavelengthPoints=2, Interpolation="Linear",
                                         OutputWorkspace="pf_mantid_attenuation")  # fmt: skip
    f = intensity_factor(m, chi=chi, phi=phi, points=points, volume=volume, mesh=mesh, center=center, mu=mu)

    # Assert: both are Monte Carlo estimates, each good to a few tenths of a percent
    assert float(out.y(0)[0]) == pytest.approx(f.F / f.volume_in_sample, rel=0.015)
