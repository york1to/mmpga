# Make Motion Planning Great Again

Repository for [this video](https://x.com/york1to/status/2138310778579198407): a robot tidying a scanned apartment in MuJoCo.

![Before and after](docs/before-after.jpg)

## Setup

```bash
git clone https://github.com/york1to/mmpga.git
cd mmpga
uv run replay.py    # on a Mac: uv run mjpython replay.py
```

This plays the recorded run (5 h 33 min of robot time) at 60x.

## Demos

Each one plans from scratch and writes `demo.npz`, which `uv run replay.py demo.npz --speed 4` plays:

| Command | Task |
|---------|------|
| `uv run demo.py put headphones=-1.14,-.14,.714` | Pick and place (start here) |
| `uv run demo.py pan` | Hang the frying pan on its hook |
| `uv run demo.py bed` | Make the bed |
| `uv run demo.py vacuum` | Vacuum the floor |

Linux or macOS. No GPU needed; more CPU cores help.

## Robot

Claude designed the robot. `cad/` has it as STEP files (`robot.step` is the whole robot, the right arm is a mirror of the left), with `parts.csv` listing what to make and what to buy. `uv run robot_cad.py` rebuilds them from the sizes in `robot.py` and `hand.py`.

It has only run in simulation. Nobody has built it yet.

## Notes

- The input is not RGB yet: the planner reads exact object poses from the simulator.
- Every move is tried many ways in parallel copies of the simulator, and one that works is kept.
- The duvet is a separate cloth simulation that follows the gripper.

## License

[MIT](LICENSE). Brand names and package artwork in the textures belong to their owners.
