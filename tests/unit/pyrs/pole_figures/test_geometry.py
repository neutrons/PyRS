"""Mount geometry: beams, rotation conventions, poles and mount matrices."""

import numpy as np
import pytest

from pyrs.pole_figures.core.geometry import AxesAtZero, Mount, MountConventions

from pyrs.core.polefigurecalculator import PoleFigureCalculator

CONV = MountConventions(incident_from="+vy")
#: the cylinder mount: turned about its long axis vz by phi
CYLINDER = MountConventions(up_axis="+vz", q_axis="+vx")
#: a tilted mount typed to 4 decimals
TILTED = (0, 0.2588, 0.9659, 0, 0.9659, -0.2588, -1, 0, 0)


# ---------------------------------------------------------------- beams and poles
@pytest.mark.parametrize("side", ["+vy", "-vy"])
def test_incident_beam_follows_beam_side(side: str) -> None:
    # Arrange
    sb = -1 if side == "+vy" else 1
    w = np.radians(28.5)

    # Act
    m = Mount(MountConventions(incident_from=side), omega=28.5, tth=57.0)  # type: ignore[arg-type]

    # Assert
    np.testing.assert_allclose(m.ki, [0, sb * np.cos(w), -np.sin(w)])


@pytest.mark.parametrize("side", ["+vy", "-vy"])
def test_symmetric_reflection_puts_q_along_vz(side: str) -> None:
    # Arrange
    m = Mount(MountConventions(incident_from=side), omega=28.5, tth=57.0)  # type: ignore[arg-type]

    # Act
    pole = m.pole(0, 0)

    # Assert
    np.testing.assert_allclose(m.q, [0, 0, 1], atol=1e-15)
    np.testing.assert_allclose(pole, [0, 0, 1], atol=1e-15)


@pytest.mark.parametrize("phi", [0, 45, 200])
def test_pole_chi90_puts_vx_along_q(phi: float) -> None:
    # Arrange
    m = Mount(MountConventions(), omega=56.0, tth=112.0)

    # Act
    pole = m.pole(90, phi)

    # Assert
    np.testing.assert_allclose(pole, [1, 0, 0], atol=1e-12)


def test_pole_vx_down_reverses_vx_and_vy() -> None:
    # Arrange
    up = Mount(MountConventions(vx_up=True), omega=45, tth=90)
    down = Mount(MountConventions(vx_up=False), omega=45, tth=90)

    # Act
    p_up, p_down = up.pole(30, 40), down.pole(30, 40)

    # Assert
    np.testing.assert_allclose(p_down, p_up * [-1, -1, 1], atol=1e-12)


def test_pole_phi_sense_mirrors_phi() -> None:
    # Arrange
    cw = Mount(MountConventions(phi_sense="clockwise_from_above"), omega=45, tth=90)
    ccw = Mount(MountConventions(phi_sense="counterclockwise_from_above"), omega=45, tth=90)

    # Act
    p_cw, p_ccw_negative = cw.pole(0, 30), ccw.pole(0, -30)

    # Assert
    np.testing.assert_allclose(p_cw, p_ccw_negative, atol=1e-12)


def test_pole_phi_sense_changes_the_pole() -> None:
    # Arrange
    cw = Mount(MountConventions(phi_sense="clockwise_from_above"), omega=45, tth=90)
    ccw = Mount(MountConventions(phi_sense="counterclockwise_from_above"), omega=45, tth=90)

    # Act
    vy_cw, vy_ccw = cw.pole(0, 30)[1], ccw.pole(0, 30)[1]

    # Assert
    assert vy_cw != pytest.approx(vy_ccw)


@pytest.mark.parametrize(
    "conv",
    [MountConventions(), CONV, MountConventions(vx_up=False), CYLINDER,
     MountConventions(mount_from="matrix", sample_to_instrument=TILTED),
     MountConventions(phi_sense="counterclockwise_from_above", chi_tilts_up_axis_toward_Q=False)],
    ids=["default", "plus_vy", "vx_down", "cylinder", "tilted", "ccw_chi_reversed"],
)  # fmt: skip
def test_pole_is_unit_vector(conv: MountConventions) -> None:
    # Arrange
    rng = np.random.default_rng(11)
    angles = rng.uniform(-180.0, 180.0, (50, 2))
    m = Mount(conv, omega=31.0, tth=73.0)

    # Act
    norms = [np.linalg.norm(m.pole(chi, phi)) for chi, phi in angles]

    # Assert
    np.testing.assert_allclose(norms, 1.0, atol=1e-12)


def test_poles_vectorized_equal_pole() -> None:
    # Arrange
    m = Mount(CYLINDER, omega=45, tth=90)

    # Act
    poles = m.poles([0, 30, 90], [10, 20, 30])

    # Assert
    np.testing.assert_allclose(poles, [m.pole(0, 10), m.pole(30, 20), m.pole(90, 30)], atol=1e-15)


def test_mirrored_pole_at_phi0_is_vy_reflection() -> None:
    # Arrange
    rng = np.random.default_rng(5)
    m, mirror = Mount(CONV, omega=30, tth=70), Mount(CONV.mirrored(), omega=30, tth=70)

    # Act
    pairs = [(m.pole(chi, 0.0), mirror.pole(chi, 0.0)) for chi in rng.uniform(-90.0, 90.0, 20)]

    # Assert
    for pole, mirrored in pairs:
        np.testing.assert_allclose(mirrored, pole * [1, -1, 1], atol=1e-12)


def test_mirrored_pole_is_vy_reflection_at_negative_phi() -> None:
    """A reflection across vy turns the phi rotation (about e_x) the other way, so phi changes sign."""
    # Arrange
    rng = np.random.default_rng(6)
    m, mirror = Mount(CONV, omega=30, tth=70), Mount(CONV.mirrored(), omega=30, tth=70)

    # Act
    pairs = [(m.pole(chi, phi), mirror.pole(chi, -phi)) for chi, phi in rng.uniform(-180.0, 180.0, (20, 2))]

    # Assert
    for pole, mirrored in pairs:
        np.testing.assert_allclose(mirrored, pole * [1, -1, 1], atol=1e-12)


# ---------------------------------------------------------------- eta slices
@pytest.mark.parametrize("eta", [-12.0, 7.5, 20.0])
def test_eta_kf_is_unit_vector(eta: float) -> None:
    # Arrange
    tth = 85.0

    # Act
    m = Mount(CONV, omega=40.0, tth=tth, eta_deg=eta)

    # Assert
    assert np.linalg.norm(m.kf) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("eta", [-12.0, 7.5, 20.0])
def test_eta_kf_keeps_two_theta_to_ki(eta: float) -> None:
    # Arrange
    tth = 85.0

    # Act
    m = Mount(CONV, omega=40.0, tth=tth, eta_deg=eta)

    # Assert
    angle = np.degrees(np.arccos(np.clip(m.ki @ m.kf, -1, 1)))
    assert angle == pytest.approx(tth, abs=1e-9)


@pytest.mark.parametrize(("eta", "sign"), [(-12.0, 1.0), (7.5, 1.0), (20.0, -1.0)])
def test_eta_kf_leaves_plane_by_sin_eta(eta: float, sign: float) -> None:
    """On the Debye cone kf . e_x = sin(2theta) sin(eta), with the eta sign of the mount."""
    # Arrange
    tth = 85.0
    conv = MountConventions(incident_from="+vy", eta_up_sign=sign)

    # Act
    m = Mount(conv, omega=40.0, tth=tth, eta_deg=eta)

    # Assert
    assert m.kf[0] == pytest.approx(np.sin(np.radians(tth)) * np.sin(np.radians(sign * eta)), abs=1e-12)


def test_eta_q_is_unit_vector() -> None:
    # Arrange
    m = Mount(CONV, omega=40.0, tth=85.0, eta_deg=15.0)

    # Act
    q = m.q

    # Assert
    assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-12)


def test_eta_q_bisects_the_beams() -> None:
    # Arrange
    m = Mount(CONV, omega=40.0, tth=85.0, eta_deg=15.0)

    # Act
    q = m.q

    # Assert
    assert q @ m.kf == pytest.approx(-(q @ m.ki), abs=1e-12)


# ---------------------------------------------------------------- conventions
def test_cradle_chi_adds_offset() -> None:
    # Arrange
    c = MountConventions(chi_offset_deg=90.0)

    # Act
    chi = c.cradle_chi(-90.0)

    # Assert
    assert chi == 0.0


def test_logged_chi_inverts_cradle_chi() -> None:
    # Arrange
    c = MountConventions(chi_offset_deg=90.0)

    # Act
    back = c.logged_chi(c.cradle_chi(12.5))

    # Assert
    assert back == 12.5


def test_mirrored_flips_only_the_beam_side() -> None:
    # Arrange
    c = MountConventions(incident_from="+vy", chi_offset_deg=5)

    # Act
    mirrored = c.mirrored()

    # Assert
    assert mirrored == MountConventions(incident_from="-vy", chi_offset_deg=5)


def test_from_dict_misspelled_key_raises() -> None:
    # Arrange
    d = {"phi_sence": "clockwise_from_above"}

    # Act / Assert
    with pytest.raises(ValueError, match=r"phi_sence \(did you mean phi_sense\?\)"):
        MountConventions.from_dict(d)


def test_from_dict_ignores_note_keys() -> None:
    # Arrange
    d = {"_note": "a note", "incident_from": "+vy"}

    # Act
    conv = MountConventions.from_dict(d)

    # Assert
    assert conv.incident_from == "+vy"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"phi_sense": "clockwise"}, "phi_sense must be one of"),
        ({"vx_up": "false"}, "vx_up must be true or false"),
        ({"eta_up_sign": 0.0}, "eta_up_sign"),
        ({"up_axis": "+vz", "q_axis": "-vz"}, "different"),
        ({"mount_from": "matrix", "sample_to_instrument": (1, 0, 0, 0, 2, 0, 0, 0, 1)}, "not a rotation"),
        ({"mount_from": "matrix", "sample_to_instrument": (-1, 0, 0, 0, 1, 0, 0, 0, 1)}, "reflection"),
        ({"mount_from": "tilted"}, "mount_from must be one of"),
        ({"mount_from": "matrix", "sample_to_instrument": (1, 0, 0)}, "needs 9 values"),
        ({"sample_to_instrument": TILTED}, "mount_from is 'axes'"),
        ({"mount_from": "matrix", "up_axis": "+vz", "q_axis": "+vx"}, "mount_from is 'matrix'"),
    ],
    ids=[
        "phi_sense",
        "vx_up",
        "eta_up_sign",
        "parallel_axes",
        "not_rotation",
        "reflection",
        "mount_from",
        "matrix_size",
        "matrix_unused",
        "axes_unused",
    ],  # fmt: skip
)
def test_conventions_bad_value_raises(kwargs: dict, message: str) -> None:
    # Arrange
    bad = kwargs

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        MountConventions(**bad)


@pytest.mark.parametrize(
    ("block", "want"),
    [
        ({"sample_to_instrument": list(TILTED)}, MountConventions(mount_from="matrix", sample_to_instrument=TILTED)),
        ({"sample_to_instrument": None, "up_axis": "+vz", "q_axis": "+vx"},
         MountConventions(up_axis="+vz", q_axis="+vx")),
    ],
    ids=["matrix", "null"],
)  # fmt: skip
def test_from_dict_block_without_mount_from(block: dict, want: MountConventions) -> None:
    """A conventions block written before mount_from existed loads with the mount it meant."""
    # Arrange
    d = block

    # Act
    conv = MountConventions.from_dict(d)

    # Assert
    np.testing.assert_array_equal(conv.M0, want.M0)
    assert conv.mount_from == want.mount_from


# ---------------------------------------------------------------- mount matrices
def test_default_mount_is_identity() -> None:
    # Arrange
    conv = MountConventions()

    # Act
    M0 = conv.M0

    # Assert
    assert np.array_equal(M0, np.eye(3))


@pytest.mark.parametrize("conv", [MountConventions(vx_up=False), MountConventions(up_axis="-vx")],
                         ids=["vx_up_false", "up_axis_minus_vx"])  # fmt: skip
def test_vx_down_mount_reverses_vx_and_vy(conv: MountConventions) -> None:
    # Arrange
    want = np.diag([-1.0, -1.0, 1.0])

    # Act
    M0 = conv.M0

    # Assert
    assert np.array_equal(M0, want)


def test_axes_at_zero_names_cylinder_axes() -> None:
    # Arrange
    conv = CYLINDER

    # Act
    axes = conv.axes_at_zero()

    # Assert
    assert axes == AxesAtZero(up="+vz", across="-vy", q="+vx")


def test_cylinder_mount_is_proper_rotation() -> None:
    # Arrange
    conv = CYLINDER

    # Act
    det = np.linalg.det(conv.M0)

    # Assert
    assert det == pytest.approx(1.0)


@pytest.mark.parametrize("phi", [0.0, 37.0, 180.0])
def test_cylinder_chi0_poles_lie_on_vz_equator(phi: float) -> None:
    # Arrange
    m = Mount(CYLINDER, omega=45, tth=90)  # omega = theta: Q along e_z at chi 0

    # Act
    pole = m.pole(0.0, phi)

    # Assert
    assert abs(pole[2]) < 1e-12


@pytest.mark.parametrize("phi", [0.0, 37.0, 180.0])
def test_cylinder_chi90_pole_is_phi_axis(phi: float) -> None:
    # Arrange
    m = Mount(CYLINDER, omega=45, tth=90)

    # Act
    pole = m.pole(90.0, phi)

    # Assert
    np.testing.assert_allclose(np.abs(pole), [0, 0, 1], atol=1e-12)


def test_matrix_mount_equals_axis_mount() -> None:
    # Arrange
    mat = (0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0)  # rows: up, across, Q in vx, vy, vz

    # Act
    conv = MountConventions(mount_from="matrix", sample_to_instrument=mat)

    # Assert
    assert np.array_equal(conv.M0, CYLINDER.M0)


def test_typed_tilted_matrix_is_made_orthonormal() -> None:
    # Arrange
    typed = TILTED

    # Act
    conv = MountConventions(mount_from="matrix", sample_to_instrument=typed)

    # Assert
    np.testing.assert_allclose(conv.M0 @ conv.M0.T, np.eye(3), atol=1e-12)


def test_axes_at_zero_marks_tilted_axis() -> None:
    # Arrange
    conv = MountConventions(mount_from="matrix", sample_to_instrument=TILTED)

    # Act
    up = conv.axes_at_zero().up

    # Assert
    assert up == "~+vz"


# ---------------------------------------------------------------- PyRS's PoleFigureCalculator (ground_truths.md)
@pytest.mark.parametrize(("two_theta", "omega"), [(90.0, 45.0), (105.0, 52.5), (57.0, 28.5), (90.0, 40.0),
                                                  (105.0, 60.0)])  # fmt: skip
def test_pole_matches_pyrs_polefigurecalculator(two_theta: float, omega: float) -> None:
    """Same pole as PyRS's PoleFigureCalculator, mapped as in ground_truths.md."""
    # Arrange
    calc = PoleFigureCalculator()
    m = Mount(MountConventions(), omega=omega, tth=two_theta)
    chi, phi = (g.ravel() for g in np.meshgrid(np.arange(0.0, 91.0, 15.0), np.arange(0.0, 360.0, 15.0)))

    # Act
    ours = np.array([m.pole(c, f) for c, f in zip(chi, phi, strict=True)])
    alpha_beta = np.radians([calc.rotate_project_q(two_theta / 2, omega, 90.0 - c, f, 0.0)
                             for c, f in zip(chi, phi, strict=True)])  # fmt: skip
    theirs = np.sin(alpha_beta[:, :1]) * np.c_[np.cos(alpha_beta[:, 1]), np.sin(alpha_beta[:, 1])]

    # Assert: chi_PyRS = 90 - chi and PyRS (x, y, normal) = (vy, vz, -vx), up to the sign of the pole (h and -h are
    # one pole)
    np.testing.assert_allclose(theirs, -ours[:, 1:], atol=1e-12)
