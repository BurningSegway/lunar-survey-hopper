# Telemetry dashboard (Teleplot-style, in the browser)

This tool runs on the Raspberry Pi that is connected to the Teensy over USB. It reads the
Teensy's serial output and serves a live plotting dashboard that any device on the
network can open in a browser.

```
Teensy --USB serial--> Pi: telemetry_server.py --HTTP/SSE--> browser(s)
```

* Uses the **Teleplot format** the firmware already prints: `>name:value`
  (also `>name:ts:value`, `>name:v§unit|flags`, `>name:1;2;3`).
* All other lines (`ODrives running!`, warnings, ...) appear in the **console** at the bottom.
* **Auto-detects the Teensy** (USB VID 0x16C0, falling back to `/dev/ttyACM*`) and
  **reconnects automatically** after a reset, a re-flash or an unplug.
* **Recording is off by default.** Press **Record** in the page (or start with `--record`) to write
  `recordings/telemetry_<date>.csv` on the Pi, one `timestamp_s,name,value` row per sample. Each time you start
  recording, a new file is created. The file starts with the Teensy's channel list, so you can see which prints were on.
* The page needs **no internet access**: it has no CDN or external libraries, so it works when the
  Pi runs its own Wi-Fi hotspot in the field.
* Several browsers can watch at once. A newly opened page receives the last 5 minutes of history.

## Setup on the Pi

```bash
sudo apt install python3-serial      # or: pip install -r requirements.txt
sudo usermod -aG dialout $USER       # serial port access; log out and back in afterwards
python3 telemetry_server.py
```

Then open `http://<pi-hostname-or-ip>:8080`, for example `http://raspberrypi.local:8080`.

Note: only one program can own the serial port. Close the PlatformIO serial monitor or
Teleplot if they are open on the same port. To flash the Teensy from the Pi, stop the
dashboard first.

### Options

| flag | default | |
|---|---|---|
| `--port /dev/ttyACM0` | auto | serial device |
| `--http-port 8080` | 8080 | web port |
| `--history 300` | 300 s | history sent to newly opened pages |
| `--record` | off | start recording right away (otherwise use the Record button) |
| `--record-dir DIR` | `./recordings` | where CSV recordings are written |
| `--udp-port 47269` | 47269 | UDP input for other machines, e.g. Vicon (`0` = off), see below |
| `--udp-host 0.0.0.0` | all interfaces | UDP bind address |
| `--udp-hello HOST[:PORT]` | off | send a hello every second to the Vicon PC (port 47270), so it can reply through a NAT router; use with `vicon_to_dashboard.py --listen` |
| `--demo` | off | fake LQR-like data plus a repeating hop (burn + ballistic channels) and fake Vicon data, for trying the UI without hardware |
| `--demo-no-vicon` | off | with `--demo`: leave out the fake Vicon data |

### Start on boot

Edit the `User` and paths in `telemetry-dashboard.service`, then follow the instructions
in the comments at the top of that file.

## Using the dashboard

* **Click** a variable in the left list to open a new chart for it.
* **Drag** a variable onto an existing chart to overlay it.
* Click a **legend entry** to remove that series from its chart. Use × to close a chart.
* **Hover** over a chart to read the values at that point in time.
* **Space** (or the Pause button) freezes the view while data keeps being collected.
* **Window** sets the visible time span. **Columns** sets the chart grid layout.
* The chart layout is saved in the browser (localStorage), so it comes back after a reload.
* **Cube** opens a 3D attitude view. It shows the hopper as a cube rotated by the attitude the Teensy reports, inside the
  IMU's inertial frame (Xsens default ENU: X = East, Y = North, Z = Up, dashed axes over a ground grid). Body axes
  are solid (x red, y green, z blue), and the faces are labelled ±X/±Y/±Z.
  It uses the `quat` channel (q-w..q-z) when that is printing, and falls back to `euler` (Roll/Pitch/Yaw, Z-Y-X).
  If neither is on, opening the cube switches `quat` on. The cube opens in its own pane to the right of the charts.
  Drag the divider to resize the pane, and double-click the divider to reset its width. Drag inside the cube view to orbit, and double-click to reset the view.
  When paused, the cube shows the paused moment. Hovering over any chart shows the attitude at that point in time.
* The cube pane has an **Attitude / Trajectory** switch. **Trajectory** shows the firmware's trajectory estimate in
  ENU metres with the launch point as origin (the view auto-scales, and the grid spacing is shown at the bottom):
  * solid orange: the **burn** path, integrated on the Teensy (`burn` channel, PosE/N/U), ending at the cutoff point;
  * dashed blue: the predicted drag-free **ballistic arc** p_c + v0·τ − ½gτ², redrawn from v0, FlightTime and
    LandE/N (`ballistic` channel), with its apex, the predicted landing point (×) and ground shadows;
  * the hopper as a small cube at its current position (PredE/N/U in flight, PosE/N/U during the burn),
    rotated by its attitude when `quat` or `euler` is on.

  * purple: the **Vicon ground truth** when [`software/vicon_bridge`](../vicon_bridge/README.md) is streaming. It is
    aligned to the launch point and rotated by the **Vicon hdg** offset (type a value, or press **from attitude**), and
    after landing the header shows the landing error **Δland vs Vicon**.

  The header shows the phase and v0 (speed, elevation, heading), apex height, range and flight time. Switching to
  Trajectory turns on `burn` and `ballistic` if they are off. The cube stops at the predicted landing point. The last
  hop stays on screen after touchdown, even when the landing shock briefly looks like a launch, and is only replaced
  once a new burn starts. Pausing or hovering over a chart replays it.
* **Record / Stop recording** writes everything that arrives (all variables plus console lines) to a file on the Pi.
* **Export CSV** downloads the server's in-memory history as a wide table, like Teleplot's export. This covers all
  variables since the server started or since the last **Clear**, up to 50,000 points per variable
  (`--max-points`). It does **not** depend on the chart window or on which variables are plotted.
  **Clear** wipes that history for all viewers. Clear does not affect a running recording.

### Choosing what the Teensy prints

The LQR firmware groups its prints into **channels**, defined in
`teensy-firmware/teensy-lqr-stabilizer/include/telemetry.h` and in the table at the top of `main.cpp`.
The **Teensy prints** panel at the top of the sidebar lists them:

* Use a checkbox to turn a channel on or off. The Teensy confirms each change, and the panel then shows its real state.
* The rate selector sets the Teensy's print rate for all channels (default 50 Hz).
* The variable list also shows variables whose channel is **off** (greyed out). Clicking one
  switches its channel on and opens a chart for it.
* Your selection is saved in `channels.json`. It is **re-applied automatically** whenever the Teensy
  reboots or reconnects, so you don't need to re-flash to change what is printed.

The console's input box sends any line to the Teensy. The Teensy understands these commands, which also work from any serial monitor:

```
tlm?              list channels (reply: "#tlm {json}")
tlm <name> 1|0    channel on/off, e.g. "tlm lqr_state 1"
tlm all 1|0       every channel on/off
tlm rate <ms>     print period, 10..1000 ms
```

To add a new print in the firmware, add an entry to `TelemetryChannelId`, add a matching row to
`telemetryChannels[]`, and add the `Telemetry::value(...)` calls in the telemetry block at the end of `loop()`.
The dashboard picks the new channel up automatically.

Timestamps are taken on the Pi when each line arrives. A device timestamp in `>name:ts:value`
is ignored.

## Data from other machines (Vicon ground truth)

The server also listens on **UDP port 47269** (Teleplot's port) for the same `>name:value` lines the Teensy
prints. Use this to send data from another machine on the network, such as the Vicon ground-truth trajectory.
The values show up as normal variables in the sidebar. They are charted, recorded, exported and cleared together
with the Teensy data. A **udp** pill in the header shows who is sending.

* Send **one datagram per motion-capture frame**, with one line per value separated by `\n`. All values in a datagram
  get the same arrival timestamp on the Pi, so a frame's X/Y/Z stay together.
* Lines that don't start with `>` appear in the console as `[udp <sender ip>] text`. `#tlm` catalog lines are ignored.
* Timestamps are taken when the data arrives at the Pi, the same as for serial data. On a LAN this adds a few ms of latency.
* There is no authentication: anyone on the network can send to the port. Use `--udp-host` to bind to one interface,
  or `--udp-port 0` to turn it off.
* If the Pi runs a firewall, open the port: `sudo ufw allow 47269/udp`.

For Vicon, use the ready-made bridge in [`software/vicon_bridge`](../vicon_bridge/README.md).
[`udp_sender_example.py`](udp_sender_example.py) is a minimal template for other senders. It needs only the Python
standard library:

```python
from udp_sender_example import DashboardSender
dash = DashboardSender("raspberrypi.local")   # the Pi running telemetry_server.py
dash.send(ViconX=x, ViconY=y, ViconZ=z)       # once per frame, metres
```

Run it directly (`python3 udp_sender_example.py raspberrypi.local`) to stream a fake hop at 100 Hz for testing.

## Performance note

The firmware prints at 50 Hz, about 8 values per tick (around 400 lines/s). The Pi handles this easily. The
server sends updates to browsers in batches about 20 times a second, and dense plots are decimated
to one min/max pair per pixel column.

## Plotting a CSV offline (`plot_telemetry.py`)

`plot_telemetry.py` plots a downloaded CSV with matplotlib on your own computer. It reads both formats:
**Export CSV** (wide) and the **Record** files (long). It needs `pip install numpy matplotlib`.

```bash
python plot_telemetry.py telemetry.csv              # position, velocity, attitude and trajectory figures
python plot_telemetry.py telemetry.csv --list       # columns, hops found, and the Vicon alignment used
python plot_telemetry.py telemetry.csv --hop 3      # the same figures for one hop
python plot_telemetry.py telemetry.csv -c PosU,PredU,ViconU -c Roll,ViconRoll -c "omega*"   # own subplots
python plot_telemetry.py telemetry.csv --hop 3 --save plots                                  # PNGs instead of windows
```

Each `-c` adds one subplot, and comma-separated names in it are overlaid. Wildcards work. `--t0/--t1` set the time window
(in seconds since the start of the file).

Vicon is put in the estimator's frame (ENU, launch point as origin), and the result is added as extra columns:
`ViconE/N/U`, `ViconVelE/N/U`, `Vicon-q-w..z` (segment -> ENU), `ViconRoll/Pitch/Yaw`, and the IMU vs Vicon
attitude error `AttErr`, `AttErrRoll/Pitch/Yaw`. The alignment is done per hop (`--align hop`, default). The origin
is the Vicon position at rest before the launch, the same rule the dashboard uses. The heading offset is chosen so the
Vicon attitude has the IMU heading at that moment. It is estimated again after a firmware heading reset (Yaw jumps).
Other options: `--align global [--align-at T]` (a single alignment), `--yaw-offset DEG` (fixed heading offset),
`--att-align full` (also remove the small tilt difference at the alignment moment), and `--align none` (raw Vicon frame).
The LQR error quaternion `qe-x..z` (vector part of `q_e = conj(q_ref) ⊗ q`) is converted to Euler angles as
`QeRoll/QePitch/QeYaw`, with the same error computed from Vicon as `ViconQeRoll/Pitch/Yaw`. These get their own figure.
They are blank while the controller is off, because the firmware then keeps printing the last value. The commanded
attitude `q_ref ⊗ r` is in `RefRoll/RefPitch/RefYaw`, where r comes from the `lqr_ref` channel (`r-x..z`), or r = 0
if that channel was not recorded. It gets a figure with the robot and Vicon attitude.
For reference-tracking tests, `--figs tracking` draws only the tracking figures, one per controlled axis
(`<csv>_tracking_roll.png` etc. with `--save`). Each shows the attitude with the reference `q_ref ⊗ r` (and Vicon,
if recorded), the tracking error `conj(q_ref ⊗ r) ⊗ q` (columns `TrackErrRoll/Pitch/Yaw`), the body rate in deg/s,
the LQR torque `LQR-tau-*` with the ±`--tau-max` limit (default 0.49 Nm), and the reaction wheel speed
`WheelX/Y/Z` in rpm about each body axis (from `odrvN-vel`, mapped and signed as in the firmware: x = odrv1 (−),
y = odrv2 (+), z = odrv0 (−)). The body rate is the gyro,
`BodyRateX/Y/Z`: `GyroX/Y/Z` when logged (always live), otherwise `omega-*`; firmware that only updates it while the controller runs leaves stale,
repeated values outside control, and those are hidden; `QBodyRateX/Y/Z`, computed from the attitude quaternion, can be
plotted with `-c`. The axes are the ones with a non-zero `r` or LQR torque, or set them with
`--axes yaw`. `--figs tracking-all` puts all axes in one figure instead: one row each for attitude (reference
dash-dotted), error, body rate, torque and wheel speed, one colour per axis (roll blue, pitch red, yaw purple). `--figs` takes any
of `tracking,tracking-all,position,velocity,attitude,reference,qe,trajectory`.
When the file has a reference, t = 0 is where the reference starts (controller engaged) and the plots end where it
ends. `--file-time` switches back to time since the start of the file. Time ticks are 1 s apart, coarser for windows
over 60 s and finer for windows under 5 s; `--tick S` sets the spacing. `--pad S` also shows S seconds before and after the reference window (e.g. `--pad 10`), with the
control-active span shaded in the tracking figure. `--from-launch` starts the window at the propulsion start
(the hop launch) instead; the propulsion phase, launch to cutoff, is shaded as well. `--trim-end S` ends the window S seconds
before the control ends, e.g. `--trim-end 0.05` to leave out the time on the ground before the controller turns off.
`--title "TEXT"` replaces the figure titles. `{axis}` becomes Roll/Pitch/Yaw in the per-axis tracking figures,
`{fig}` the figure name and `{file}` the CSV name, e.g. `--title "All-axis regulation 7, {axis}"`; `--title ""` drops
the title.
If the Pi's clock jumps by days during a recording, the gap is closed and a warning is printed.
Vicon timestamps are corrected by `ViconLatencyMs` by default, because frames can arrive at the Pi in bursts.
Pass `--raw-vicon-time` to keep the arrival times.
