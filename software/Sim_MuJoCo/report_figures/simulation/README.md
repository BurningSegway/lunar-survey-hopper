# Simulation figures for the report

Each figure comes as PNG (300 or 200 dpi) and PDF. The scripts that make
them are in `scripts/`; run them from `Sim_MuJoCo`.

| Figure | Shows |
|---|---|
| `hop_transitions` | One Moon hop towards a target 13.4 m away (spawn + (13, 3.5); chosen because the bounce travels 2.5 m towards the target and the robot ends upright, at 16 deg on the slope: the earlier (15, 4) hop tipped over after the bounce) on a landscape page: side view along start -> target, cube colour = what attitude control does, arrows = body -z, the latched arcs and predicted landing spots and planes, the numbered transitions (jump command, cutoff, 0.5 m up, arc latched, apex, turn to the landing plane due, touchdown near, impacts, bounce, settling, still), and a broken-axis timeline of the hop phase and the control mode. After the bounce lands, the robot makes small hops (one of 0.54 s, ~4 cm, off the ground in the sim too) and control switches on in the air; those are merged into one "settling" entry. Timeline badges closer than one badge width are moved apart, with a leader to their line. |
| `turn_time` | The flight LQR's turn time (z axis, reference steps of 3-120 deg, one direction, time until within 2 deg) with the switch's formula t = 0.59 s + 0.0039 s/deg x angle (fitted range 10-80 deg, shaded) and single s/deg values taken from 10, 20 and 60 deg. No text in the plot (the caption explains it), legend below. Portrait page, drawn at its printed size (16 cm wide, 13 pt base font), so include it at `width=\textwidth`. |
| `seconds_per_degree` | The same data as seconds per degree (time over angle), the formula as s/deg = 0.0039 + 0.59 s / angle, and the single values as flat lines. Same size and style as `turn_time`. |

Regenerate:

```sh
# hop_transitions (~20 s to record, ~1 min to render)
.venv/bin/python report_figures/simulation/scripts/record_hop.py /tmp/hop_13_3.5.pkl 13 3.5
MUJOCO_GL=egl .venv/bin/python report_figures/simulation/scripts/render_hop_figure.py /tmp/hop_13_3.5.pkl report_figures/simulation/hop_transitions.png
.venv/bin/python report_figures/simulation/scripts/hop_events.py /tmp/hop_13_3.5.pkl   # the transitions as text

# turn_time and seconds_per_degree (~5 min)
.venv/bin/python -m benchmarks.turn_rate_benchmark --label turn_z_sweep_120_positive --gain design --directions positive --angles 120 115 110 105 100 95 90 85 80 70 60 50 40 30 25 20 15 10 7 5 3
.venv/bin/python report_figures/simulation/scripts/plot_turn_time.py benchmarks/results/turn_z_sweep_120_positive.json report_figures/simulation
```

Both depend on the simulation's current behaviour: rerun them after changes
to the hop process (the transitions, the switch to the landing plane) or to
the controller.
