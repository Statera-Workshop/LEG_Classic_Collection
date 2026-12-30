# LEG_Classic_Collection

Classic legged locomotion: 7 algorithms in one repository, one file per algorithm, all with the same layout. Part of the Physical AI
Spider Grid (PAI-SG) of the Statera Working Group.

| | |
|---|---|
| Learning paradigm | non_learning |
| Function families | M08 control, one M07 trajectory |
| Software nodes | E13, E14 (where the output is used) |
| Check level | **S, first-pass check** on small simulated problems. It is not a benchmark, not a performance claim and not evidence for a real robot. |

## Results

Seed 777. "Seeds" counts how many of the seeds 777-781 pass; every seed is a new problem set. An algorithm passes when it
beats the simple reference named in its file and meets the extra condition in `check()`.

<!-- results:begin -->
| Algorithm | Type | Function | SW nodes | Metric | Value | Reference | Verdict | Seeds |
|---|---|---|---|---|---:|---:|---|---|
| [Capture point](algorithms/capture_point.py) | algorithm | `control.reference_tracking` | E14 | pushes recovered (higher is better) | 1 | 0 | pass | 5/5 |
| [Central pattern generator](algorithms/central_pattern_generator.py) | algorithm | `control.reference_tracking` | E14 | mean phase error (share of a cycle) (lower is better) | 0.0005129 | 0.1657 | pass | 5/5 |
| [Raibert foot placement](algorithms/raibert_foot_placement.py) | algorithm | `control.reference_tracking` | E14 | RMS velocity error (m/s) (lower is better) | 0.1758 | 0.7519 | pass | 5/5 |
| [Convex MPC (single rigid body)](algorithms/srbd_mpc.py) | algorithm | `control.reference_tracking` | E14 | trots without a fall (higher is better) | 1 | 0 | pass | 5/5 |
| [Bezier swing trajectory](algorithms/swing_trajectory.py) | algorithm | `planning.path_motion_planning` | E14 | vertical speed at 1 cm above the ground (m/s) (lower is better) | 0.7186 | 1.139 | pass | 5/5 |
| [Whole-body QP](algorithms/whole_body_qp.py) | algorithm | `control.actuator_control` | E14 E13 | RMS body error (m, rad) (lower is better) | 0.004083 | 1 | pass | 5/5 |
| [ZMP preview control](algorithms/zmp_preview.py) | algorithm | `control.reference_tracking` | E14 | ZMP RMS error (m) (lower is better) | 0.01131 | 0.7492 | pass | 5/5 |
<!-- results:end -->

Details of every run: `results/NAME.json`. The same table for scripts: `catalog.csv`.

## Use

```bash
pip install -r requirements.txt   # Python 3.10 or newer
python run.py --list          # algorithms, function, software nodes
python run.py --algo capture_point
python run.py --all --repeats 4
```

Copy the file of one algorithm together with `classic_kit.py`, and the files it imports, into your project. `bench.py` holds only the simulated
problems of the checks and small shared helpers.

## Layout

| Path | Content |
|---|---|
| `algorithms/NAME.py` | the algorithm, `INFO` (type, family, paper, function, nodes, inputs, outputs, origin, limits) and `check(seed)` |
| `algorithms/bench.py` | simulated robots, sensors and maps |
| `classic_kit.py`, `run.py` | shared helpers and runner, identical in all eight collections |
| `library_check.py`, `library_check.csv` | comparison with standard libraries; packages in `requirements-check.txt` |
| `catalog.csv`, `results/` | written by `python run.py --all --write` |
| `origin.csv` | algorithms that existed as single repositories, with the original result |

## Origin

1 of the 7 algorithms come from single repositories of this organisation, which stay online with their first results.
On the original problem set 1 give the same value. See `origin.csv`.

## Comparison with standard libraries

Same input, this code against the package. It shows that the calculation is right on these inputs, not how well the method works.

| Code | Package | Compared quantity | Largest difference | Result |
|---|---|---|---:|---|
| `srbd_mpc` | osqp 1.1.3 | foot force / body weight | 2.77e-05 | agree |
| `whole_body_qp` | osqp 1.1.3 | total ground force / weight | 4.92e-07 | agree |

The other algorithms have no library comparison yet.

## Before use on a robot

Read `limits` in the file of the algorithm. The code has no real-time guarantee, no input checks and no safety function.

## Licence

MIT (see `LICENSE`). NumPy and SciPy are installed separately (BSD).
