# 2Pac: Pacman Capture the Flag agent

Contest agent of team **2Pac** (members in `TEAM.md`), built on the
[pacman-agent](https://github.com/aig-upf/pacman-agent) template.

## What is needed to run it

| Path | Purpose |
|---|---|
| `my_team.py` | The agent. Contest entry point, defines `create_team` |
| `supplementary_materials/` | **Required.** Python modules and the trained network's weights (`nn_weights.py`, 16 MB) that `my_team.py` imports |

Both must stay in the same folder. Nothing is downloaded and no files are written.

- **Python** 3.8 or newer
- **NumPy** is required (listed as available in the contest's `CONTEST.md`). Tested with Python 3.8 and NumPy 1.17 to 1.24
- Runs on a single thread and one CPU core. No GPU and no other libraries

`pacman-contest/` (submodule), `scripts/` and `requirements.txt` come from the template and are only used for local development.

## Running a game locally

1. Clone this repository and go into it
2. `git submodule update --init --remote` to get the contest framework
3. `python3.8 -m venv venv` and `source venv/bin/activate`
4. `pip install numpy`
5. `cd pacman-contest/`, then `pip install -r requirements.txt` and `pip install -e .`
6. `cd src/contest/`
7. `python capture.py -r baseline_team -b ../../../my_team.py`
