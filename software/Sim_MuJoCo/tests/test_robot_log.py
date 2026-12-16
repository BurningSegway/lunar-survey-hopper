import math
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from model_comparison.robot_log import (
    load_robot_log, load_simulink, main, plot_robot_sdi, read_xlsx_columns,
)

HEADER = ("timestamp_s,Airborne,FF-active,FF-t,FF-tau-x,FF-tau-y,FF-tau-z,GyroX,GyroY,GyroZ,"
          "odrv0-vel,odrv1-vel,odrv2-vel,q-w,q-x,q-y,q-z")
ROWS = (
    "1.0,1,0,0.00,0,0,0,9,9,9,9,9,9,1,0,0,0",  # feed-forward off: left out
    "1.0,1,1,0.01,0.35,-0.4,0.25,-0.1,-0.2,0.3,-1.0,0.5,2.0,0.9,0.1,0.2,0.3",
    "1.0,1,1,0.03,0.35,-0.4,0.25,-0.4,-0.5,0.6,-1.5,1.0,2.5,0.8,0.2,0.3,0.4",
)


class RobotLogTests(unittest.TestCase):
    def write_log(self, folder: Path) -> Path:
        path = folder / "log.csv"
        path.write_text("\n".join((HEADER, *ROWS)) + "\n")
        return path

    def test_states_are_the_reports_with_the_quaternion_scalar_last_and_wheels_on_body_axes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            t, tau, states = load_robot_log(self.write_log(Path(folder)))
        np.testing.assert_allclose(t, (0.01, 0.03))
        np.testing.assert_allclose(tau, [(0.35, -0.4, 0.25)] * 2)
        np.testing.assert_allclose(states[0, :4], (0.1, 0.2, 0.3, 0.9))  # q-x, q-y, q-z, q-w
        np.testing.assert_allclose(states[0, 4:7], (-0.1, -0.2, 0.3))  # gyro as logged
        # odrv0/1/2 logged -1.5, 1.0, 2.5 turns/s; the firmware's mapping: x = -odrv1,
        # y = +odrv2, z = -odrv0 (teensy-lqr-feedforward ODRIVE_FOR_AXIS / WHEEL_TORQUE_SIGN)
        np.testing.assert_allclose(states[1, 7:], 2.0 * math.pi * np.array((-1.0, 2.5, 1.5)))
        _, _, raw = load_robot_log(self.write_log(Path(tempfile.mkdtemp())), (0, 1, 2), (1, 1, 1))
        np.testing.assert_allclose(raw[1, 7:], 2.0 * math.pi * np.array((-1.5, 1.0, 2.5)))

    def test_figure_is_written_as_png_and_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            t, tau, states = load_robot_log(self.write_log(folder))
            plot_robot_sdi(folder / "robot_sdi.png", t, states, tau, "Robot: 50 Hz")
            self.assertGreater((folder / "robot_sdi.png").stat().st_size, 0)
            self.assertGreater((folder / "robot_sdi.pdf").stat().st_size, 0)

    def test_command_line_writes_the_labelled_figure(self) -> None:
        from unittest import mock
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            log = self.write_log(folder)
            with mock.patch("model_comparison.robot_log.RESULTS_DIR", folder / "results"), \
                    mock.patch("builtins.print"):
                main([str(log), "--label", "ff"])
            self.assertTrue((folder / "results" / "ff_sdi.png").is_file())
            self.assertTrue((folder / "results" / "ff_sdi.pdf").is_file())


def write_xlsx(path: Path, header, rows) -> None:
    """A minimal workbook like the Data Inspector's: shared-string header, number cells."""
    main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    strings = "".join(f"<si><t>{h}</t></si>" for h in header)
    cells = lambda r, values: "".join(
        f'<c r="{chr(65 + i)}{r}"{text}><v>{v}</v></c>'
        for i, (v, text) in enumerate(values))
    shared_string = ' t="s"'
    sheet_rows = [f'<row r="1">{cells(1, [(i, shared_string) for i in range(len(header))])}</row>']
    for r, row in enumerate(rows, start=2):
        sheet_rows.append(f'<row r="{r}">{cells(r, [(v, "") for v in row])}</row>')
    with zipfile.ZipFile(path, "w") as book:
        book.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main_ns}">{strings}</sst>')
        book.writestr("xl/worksheets/sheet2.xml",
                      f'<worksheet xmlns="{main_ns}"><sheetData>{"".join(sheet_rows)}</sheetData></worksheet>')


class SimulinkComparisonTests(unittest.TestCase):
    HEADER = ["time"] + [f"x_val({i})" for i in range(1, 11)]

    def test_reads_the_data_inspectors_excel_export(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.xlsx"
            write_xlsx(path, self.HEADER, [[0.0] + list(range(1, 11)), [0.5] + list(range(11, 21))])
            self.assertEqual(list(read_xlsx_columns(path)), self.HEADER)
            t, states = load_simulink(path)
        np.testing.assert_allclose(t, (0.0, 0.5))
        np.testing.assert_allclose(states[1], range(11, 21))  # x_4 stays x_4 (q_w, scalar last)

    def test_reads_export_states_csv_too(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.csv"
            path.write_text("t,q1,q2,q3,q4,wx,wy,wz,Omega_x,Omega_y,Omega_z\n"
                            "0,1,2,3,4,5,6,7,8,9,10\n0.1,1,2,3,4,5,6,7,8,9,10\n")
            t, states = load_simulink(path)
        np.testing.assert_allclose(states[0], range(1, 11))

    def test_comparison_starts_simulink_at_the_robots_first_sample(self) -> None:
        from unittest import mock
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            log = RobotLogTests.write_log(None, folder)
            _, _, robot = load_robot_log(log)
            # Simulink from the robot's first state, unchanged: no error after the shift.
            write_xlsx(folder / "run.xlsx", self.HEADER,
                       [[0.0, *robot[0]], [0.02, *robot[1]], [0.04, *robot[1]]])
            with mock.patch("model_comparison.robot_log.RESULTS_DIR", folder / "results"), \
                    mock.patch("builtins.print"):
                main([str(log), "--label", "ff", "--simulink", str(folder / "run.xlsx"),
                      "--wheel-signs", "1", "1", "-1"])
            out = np.genfromtxt(folder / "results" / "ff_vs_simulink.csv", delimiter=",", names=True)
            self.assertTrue((folder / "results" / "ff_vs_simulink_sdi.pdf").is_file())
        np.testing.assert_allclose(out["t"], (0.01, 0.03))  # shifted by the first FF-t, trimmed
        np.testing.assert_allclose(out["error_q1"], 0.0, atol=1e-12)
        # x's sign flipped against the run's (the firmware's): twice its speed apart.
        np.testing.assert_allclose(out["error_Omega_x"], -2 * out["simulink_Omega_x"])
        np.testing.assert_allclose(out["error_Omega_y"], 0.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
