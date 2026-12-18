# Simulation figures for the report

Each figure comes as PNG (300 or 200 dpi) and PDF (the camera video as MP4). The scripts that make
them are in `scripts/`; run them from `Sim_MuJoCo`.

| Figure | Shows |
|---|---|
| `hop_transitions` | One Moon hop towards a target 16.7 m away (spawn + (16, 5); recorded 2026-11-30 with the jump's 60 ms control delay and the doubled jump-aim lean: apex 18.3 m, first touchdown 3.3 m short of the target along the view line (3.7 m from it), a 1 m bounce, ends upright (2.8 deg). (13, 3.5) touched down 2.1 m beside its target, which the side view, projected along the line, drew on top of it) on a landscape page: side view along start -> target, cube colour = what attitude control does, arrows = body -z, the trajectory (the true base path; the latched arcs were dropped, user's choice, `--arcs` draws them) and the predicted landing spots and planes, the numbered transitions (jump command, cutoff (off the ground), 0.5 m up, cutoff + 60 ms (control on and arc latched, one transition), apex, turn to the landing plane due, touchdown near, impacts, bounce, settling, still), and a broken-axis timeline of the hop phase and the control mode. After the bounce lands, the robot makes small hops and control switches on in the air; those are merged into one "settling" entry. The side view's limits follow the hop; the target's label goes above it when the robot lands near it. Timeline badges closer than one badge width are moved apart, with a leader to their line. |
| `hop_camera` | The same figure for a Moon hop that flies over its target (spawn + (6, 2), 6.3 m away; the lean overshoots it: apex 17.8 m, 1.1 m beside the target, first touchdown 11.7 m out, one bounce, ends 7.5 deg from upright). No settling, so the timeline's last two segments are one. |
| `hop_camera.mp4` | The belly camera's video (`jumper_sim/camera.py`, 1280x720 H.264, 7.1 deg vertical field) of the `hop_camera` hop, from the jump command until the robot is still, at 30 frames per simulated second, so it plays in real time (12.97 s, 389 frames); encoded like the viewer's `--camera-video`. The target is in frame while body -z tracks it (small at the apex, 4.67 s; close up at the turn to the landing plane, 8.59 s); on the ground the camera, 15 cm up, sees ~2 cm of terrain. |
| `turn_time` | The flight LQR's turn time (z axis, reference steps of 3-120 deg, one direction, time until within 2 deg) with the switch's formula t = 0.59 s + 0.0039 s/deg x angle (fitted range 10-80 deg, shaded). The formula was not fitted to the plotted sweep but to the older one that turned both ways (`benchmarks/results/turn_z_sweep.json`, 2026-11-26, 10-80 deg, 20 steps): least squares gives 0.549 s + 3.85 ms/deg, then raised by its largest residual (0.041 s) so no measured step is slower. It is kept (user's choice, 2026-12-01): it lies 0.02-0.13 s above every plotted step from 10 deg on; the same fit to the plotted sweep would give 0.54 s + 4.8 ms/deg and single s/deg values taken from 10, 20 and 60 deg. No text in the plot (the caption explains it), legend below. Portrait page, drawn at its printed size (16 cm wide, 13 pt base font), so include it at `width=\textwidth`. |
| `seconds_per_degree` | The same data as seconds per degree (time over angle), the formula as s/deg = 0.0039 + 0.59 s / angle, and the single values as flat lines. Same size and style as `turn_time`. |

Regenerate:

```sh
# hop_transitions (~20 s to record, ~1 min to render)
.venv/bin/python report_figures/simulation/scripts/record_hop.py /tmp/hop_16_5.pkl 16 5
MUJOCO_GL=egl .venv/bin/python report_figures/simulation/scripts/render_hop_figure.py /tmp/hop_16_5.pkl report_figures/simulation/hop_transitions.png
.venv/bin/python report_figures/simulation/scripts/hop_events.py /tmp/hop_16_5.pkl   # the transitions as text

# hop_camera and hop_camera.mp4 (~20 s to record, ~1 min to render the figure, ~5 s the video)
.venv/bin/python report_figures/simulation/scripts/record_hop.py /tmp/hop_6_2.pkl 6 2
MUJOCO_GL=egl .venv/bin/python report_figures/simulation/scripts/render_hop_figure.py /tmp/hop_6_2.pkl report_figures/simulation/hop_camera.png
MUJOCO_GL=egl .venv/bin/python report_figures/simulation/scripts/render_camera_video.py /tmp/hop_6_2.pkl report_figures/simulation/hop_camera.mp4 30

# turn_time and seconds_per_degree (~5 min)
.venv/bin/python -m benchmarks.turn_rate_benchmark --label turn_z_sweep_120_positive --gain design --directions positive --angles 120 115 110 105 100 95 90 85 80 70 60 50 40 30 25 20 15 10 7 5 3
.venv/bin/python report_figures/simulation/scripts/plot_turn_time.py benchmarks/results/turn_z_sweep_120_positive.json report_figures/simulation
```

All depend on the simulation's current behaviour: rerun them after changes
to the hop process (the transitions, the switch to the landing plane, the
jump-aim lean) or to the controller. Recordings made before the jump's
60 ms control delay lack the `control` flag; `hop_events.py` then takes
control from the contact estimate, as it was gated then.
