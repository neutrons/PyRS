from qtpy import QtCore
import os
import pytest
import matplotlib

matplotlib.use("Agg")
from pyrs.interface.manual_reduction import manualreductionwindow  # noqa E402

pytestmark = [pytest.mark.gui, pytest.mark.integration]

wait = 100


@pytest.fixture(scope="session")
def manual_reduction_window(my_qtbot):
    r"""
    Fixture for the detector calibration window. Creating the window with a session scope and reusing it for all tests.
    This is done to avoid the segmentation fault error that occurs when the window is created with a function scope.
    """
    window = manualreductionwindow.ManualReductionWindow(None)
    return window, my_qtbot


def test_manual_reduction(tmpdir, manual_reduction_window):
    window, qtbot = manual_reduction_window
    window.show()
    qtbot.wait(wait)

    assert window.isVisible()

    # set data
    qtbot.keyClicks(window.ui.lineEdit_runNumber, "tests/data/HB2B_938.nxs.h5")
    qtbot.wait(wait)

    # set mask
    qtbot.mouseClick(window.ui.checkBox_defaultMaskFile, QtCore.Qt.LeftButton)
    qtbot.wait(wait)
    for _ in range(100):
        qtbot.keyClick(window.ui.lineEdit_maskFile, QtCore.Qt.Key_Backspace)
    qtbot.wait(wait)
    qtbot.keyClicks(window.ui.lineEdit_maskFile, "tests/data/HB2B_Mask_12-18-19.xml")
    qtbot.wait(wait)

    # set calibration
    qtbot.mouseClick(window.ui.checkBox_defaultCalibrationFile, QtCore.Qt.LeftButton)
    qtbot.wait(wait)
    for _ in range(100):
        qtbot.keyClick(window.ui.lineEdit_calibrationFile, QtCore.Qt.Key_Backspace)
    qtbot.wait(wait)
    qtbot.keyClicks(window.ui.lineEdit_calibrationFile, "tests/data/HB2B_CAL_Si333.json")
    qtbot.wait(wait)

    # set vanadium
    qtbot.keyClicks(window.ui.lineEdit_vanRunNumber, "tests/data/HB2B_1118.nxs.h5")
    qtbot.wait(wait)

    # set output directory
    qtbot.keyClicks(window.ui.lineEdit_outputDirectory, str(tmpdir))
    qtbot.wait(wait)

    # push button to run manual reduction
    qtbot.mouseClick(window.ui.pushButton_splitConvertSaveProject, QtCore.Qt.LeftButton)
    qtbot.wait(wait)

    assert window.ui.progressBar.value() == 100

    # check that the output file was made
    # should actaully check the contents, not just that it exist
    assert os.path.isfile(tmpdir.join("HB2B_938.h5"))

    # plot the detector view
    qtbot.mouseClick(window.ui.pushButton_plotDetView, QtCore.Qt.LeftButton)
    qtbot.wait(wait)

    # change to Reduced Data view, I don't know how to do that with clicking
    window.ui.tabWidget_View.setCurrentIndex(1)
    qtbot.wait(wait)
    # plot the reduction data
    qtbot.mouseClick(window.ui.pushButton_plotDetView, QtCore.Qt.LeftButton)
    qtbot.wait(wait)

    # get the data from the plot canvas and check the data limits and label
    line = window.ui.graphicsView_1DPlot.canvas().get_axis().lines[0]
    assert line.get_label() == "sub-run: 1, 2theta = 90.00050354003906"
    assert line.get_xdata().min() == pytest.approx(81.88640540875517)
    assert line.get_xdata().max() == pytest.approx(98.06382403754796)
    # first data point is a nan so exclude it
    assert line.get_ydata()[1::].min() == pytest.approx(136.97619047619048)
    assert line.get_ydata()[1::].max() == pytest.approx(1037.9183222958056)


def test_manual_reduction_subruns(tmpdir, manual_reduction_window):
    window, qtbot = manual_reduction_window
    window.show()
    qtbot.wait(wait)

    assert window.isVisible()

    # set data
    qtbot.keyClicks(window.ui.lineEdit_runNumber, "tests/data/HB2B_1431.nxs.h5")
    qtbot.wait(wait)

    # set mask
    qtbot.mouseClick(window.ui.checkBox_defaultMaskFile, QtCore.Qt.LeftButton)
    qtbot.wait(wait)
    for _ in range(100):
        qtbot.keyClick(window.ui.lineEdit_maskFile, QtCore.Qt.Key_Backspace)

    qtbot.wait(wait)
    qtbot.keyClicks(window.ui.lineEdit_maskFile, "tests/data/HB2B_Mask_12-18-19.xml")
    qtbot.wait(wait)

    # set calibration
    qtbot.mouseClick(window.ui.checkBox_defaultCalibrationFile, QtCore.Qt.LeftButton)
    qtbot.wait(wait)
    for _ in range(100):
        qtbot.keyClick(window.ui.lineEdit_calibrationFile, QtCore.Qt.Key_Backspace)
    qtbot.wait(wait)
    qtbot.keyClicks(window.ui.lineEdit_calibrationFile, "tests/data/HB2B_CAL_Si333.json")
    qtbot.wait(wait)

    # set vanadium
    qtbot.keyClicks(window.ui.lineEdit_vanRunNumber, "tests/data/HB2B_1118.nxs.h5")
    qtbot.wait(wait)

    # set output directory
    qtbot.keyClicks(window.ui.lineEdit_outputDirectory, str(tmpdir))
    qtbot.wait(wait)

    # push button to run manual reduction
    qtbot.mouseClick(window.ui.pushButton_splitConvertSaveProject, QtCore.Qt.LeftButton)
    qtbot.wait(wait * 10)

    assert window.ui.progressBar.value() == 100

    # plot the detector view
    qtbot.mouseClick(window.ui.pushButton_plotDetView, QtCore.Qt.LeftButton)
    qtbot.wait(wait)

    # change sub_run
    for _ in range(10):
        qtbot.keyClick(window.ui.comboBox_sub_runs, QtCore.Qt.Key_Down)
        qtbot.wait(wait)

    # change to Reduced Data view, I don't know how to do that with clicking
    window.ui.tabWidget_View.setCurrentIndex(1)
    qtbot.wait(wait)

    # change sub_run
    for _ in range(10):
        qtbot.keyClick(window.ui.comboBox_sub_runs, QtCore.Qt.Key_Up)
        qtbot.wait(wait)

    window.hide()


def test_unusable_wavelength_shows_error(tmpdir, manual_reduction_window, monkeypatch):
    """Regression (#1172): a calibration without a usable wavelength is reported, not raised out of the slot"""
    # Arrange
    window, qtbot = manual_reduction_window
    bad_calibration = tmpdir.join("zero_wavelength.json")
    bad_calibration.write(
        '{"Shift_x": 0.0, "Shift_y": 0.0, "Shift_z": 0.0, "Rot_x": 0.0, "Rot_y": 0.0, "Rot_z": 0.0, '
        '"TTH_0": 0.0, "Lambda": 0.0, "error_Shift_x": 0.0, "error_Shift_y": 0.0, "error_Shift_z": 0.0, '
        '"error_Rot_x": 0.0, "error_Rot_y": 0.0, "error_Rot_z": 0.0, "error_TTH_0": 0.0, "error_Lambda": 0.0, '
        '"Status": 1}'
    )
    window.ui.lineEdit_runNumber.setText("tests/data/HB2B_938.nxs.h5")
    window.ui.lineEdit_maskFile.setText("tests/data/HB2B_Mask_12-18-19.xml")
    window.ui.lineEdit_calibrationFile.setText(str(bad_calibration))
    window.ui.lineEdit_vanRunNumber.setText("")
    window.ui.lineEdit_outputDirectory.setText(str(tmpdir))
    messages = []
    monkeypatch.setattr(
        "pyrs.interface.manual_reduction.manual_reduction_viewer.pop_message",
        lambda parent, message, detailed_message=None, message_type="error": messages.append(detailed_message),
    )

    # Act
    qtbot.mouseClick(window.ui.pushButton_splitConvertSaveProject, QtCore.Qt.LeftButton)
    qtbot.wait(wait)

    # Assert
    assert len(messages) == 1
    assert "unusable wavelength" in messages[0]
    assert str(bad_calibration) in messages[0]


def test_is_checked_reads_qt_and_signal_states():
    """Regression (#1122): PyQt5's Qt.CheckState is an int subclass with no `.value`"""
    from pyrs.interface.manual_reduction.manual_reduction_viewer import ManualReductionViewer

    # Arrange - what checkState() returns, then what the stateChanged signal carries
    states = [QtCore.Qt.Checked, QtCore.Qt.Unchecked, 2, 0]

    # Act
    checked = [ManualReductionViewer._is_checked(state) for state in states]

    # Assert
    assert checked == [True, False, True, False]


def test_is_checked_without_value_attribute(monkeypatch):
    """Regression (#1122): PyQt5's kind of CheckState, emulated so that a Qt6-only run covers it too"""
    from types import SimpleNamespace

    from pyrs.interface.manual_reduction import manual_reduction_viewer as viewer_module

    # Arrange
    class IntCheckState(int):
        pass

    monkeypatch.setattr(viewer_module, "Qt", SimpleNamespace(CheckState=IntCheckState))

    # Act
    checked = [viewer_module.ManualReductionViewer._is_checked(IntCheckState(value)) for value in (2, 0)]

    # Assert
    assert checked == [True, False]
