**English** | [中文](README.zh-CN.md)

# Self-triggered reinforcement learning for home energy management

Code, trained policies and results for the paper *Learning the Timing and Content of Device Commands: Self-Triggered
Hybrid-Action Reinforcement Learning for Home Energy Management* (X. Du, F. Luo, W. Zhou, J. Wen, Y. Fu). The package contains the
results reported in the paper and the programs that produce them.

- Code: <https://github.com/Hycent-duxiao/self-triggered-home-energy>
- Data: <https://doi.org/10.5281/zenodo.25475364>

A device keeps executing its current command until a new one arrives, so a home energy controller has to decide when to send a new
command and which one. ST-MHSAC (self-triggered masked hybrid soft actor-critic) learns both decisions in one policy: it first
chooses the interval to the next decision and then, for this interval, retains the current command of each device or selects a new
operating mode and power.

## Quick start

Python 3.11. Everything before the tests takes a few minutes in all.

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt
python unpack.py                                # archives/ -> runs/ (275 MB)

python -m paper.results                         # Tables 6 to 8 and every number of the text -> paper/results/
python -m paper.household                       # Tables 2 and 9 -> paper/results/
python -m paper.figures                         # Figs. 4-12 -> paper/figures/ (needs LuaLaTeX and the STIX Two fonts)

# a stored policy on the four test weeks again: the metrics are those of runs/home1-st_mhsac-d0.03-s0 (seconds)
python -m pipeline.evaluate runs/home1-st_mhsac-d0.03-s0 --output again
python -m pytest -q tests                       # tests (about six minutes)
```

The stored evaluations were made on several types of processors. On another one, ST-MHSAC and all its variants repeat the stored
returns to within 0.01. A baseline whose scores for two actions are nearly equal can decide differently after a rounding error, and
the rest of the week then differs too. When all 350 policies were evaluated again on an Apple processor, this changed the return of 36
of them by more than 0.01, 19 of these from Trigger SAC: by up to 61 for one policy and up to 6.4 for a mean over the seeds. No
comparison of the paper changed its significance.

## Main results

Main home, four test weeks, mean over ten seeds; a higher return is better.

| Controller | Return | Commands per day | Decisions per day | Electricity cost (cent/h) |
|---|---|---|---|---|
| ST-MHSAC | −1434 | 47 | 69 | 28.0 |
| Strongest learning baseline (Hybrid SAC-36, DB) | −1625 | 137 | 288 | 28.3 |
| On/off thermostat | −1585 | 65 | 288 | 36.7 |
| MPC | −1127 | 49 | 288 | 28.5 |

All controllers, variants and homes with all metrics: [`paper/results/RESULTS.md`](paper/results/RESULTS.md); every statistical
comparison: `paper/results/tests.csv`.

## Contents

| Folder | Content |
|---|---|
| `hem_world/` | the simulated household: building, heat pump, water heater, washing machine, PV, meter |
| `hem/` | command interface, decision timing, deadband, reward, metrics; on/off thermostat and MPC |
| `hybrid_space/` | the masked hybrid action space |
| `agents/` | ST-MHSAC (`st_mhsac.py`) and the learning baselines (`sac.py`, `taac.py`, `hybrid_sac.py`, `da_ac.py`) |
| `pipeline/` | training, evaluation, the list of all runs, an independent check of every evaluation trace (`audit.py`) |
| `configs/` | all settings: `methods.yaml` (methods and variants), `experiment.yaml` (weeks, reward, training, runs), `references.yaml` (thermostat, MPC), `homes/` (the five homes) |
| `data/` | inputs of the five homes |
| `archives/`, `runs/` | trained policies and results, packed and unpacked |
| `paper/` | tables, numbers and figures of the paper |
| `tests/` | tests of the simulator, the agents, the pipeline and the stored results |

A run is named `<home>-<method>[-d<deadband>]-s<seed>`; `d0.03` is a deadband of 3 % of the rated power. It holds the
configuration (`run.json`), the validation returns during training (`validation.json`), the selected policy (`policy.npz`) and the
metrics on the test weeks (`test_metrics.json`). The traces of the test weeks (`test_trace.csv.gz`, every state and command at each
five-minute step) are included for the runs that the figures and the text of Sections 6.1 to 6.4 read; `pipeline.evaluate` writes
those of any other run.

| Name in `configs/methods.yaml` | In the paper |
|---|---|
| `st_mhsac` | ST-MHSAC; `d0` and `d0.1` are the deadbands of 0 and 10 % |
| `fixed_5`, `fixed_15`, `fixed_30`, `fixed_60` | Fixed 5, 15, 30, 60 min |
| `independent_commands`, `no_decision_cost` | Interval-independent commands, No decision cost |
| `unweighted_entropy`, `equal_entropy` | Unweighted entropy, Equal entropy weight |
| `no_retention`, `fixed_15_no_retention`, `propose_then_filter` | No retention, Fixed 15 min without retention, Propose-then-filter |
| `every_step_sac`, `trigger_sac`, `taac`, `hybrid_sac`, `da_ac` | Every-step SAC, Trigger SAC, TAAC-HEM, Hybrid SAC-36, DA-AC-36; with `d0.03` the versions "DB" |
| `hybrid_sac_15min`, `hybrid_sac_each_step` | the controls "15 min" and "4× updates" of the strongest baseline |
| `st_mhsac_command_<weight>`, `hybrid_sac_command_<weight>` | both controllers trained with another weight of the command cost (0.1 in all other runs) |

## Where each figure and table comes from

| Paper | Program | Reads |
|---|---|---|
| Figs. 1-3 (schematics) | `paper/schematics/fig01_control.py`, `fig02_environment.py`, `fig03_architecture.py` (need Google Chrome, poppler and TeX Live) | none |
| Tables 2 and 9 | `paper/household.py` | `configs/homes/`, `data/` |
| Tables 3 and 4 | `configs/methods.yaml`, `configs/experiment.yaml` | settings |
| Fig. 4, Table 6 | `paper/figures.py overall`, `paper/results.py` | metrics of `home1`, batches `main` and `controls` |
| Fig. 5, Table 7 | `paper/figures.py effects`, `paper/results.py` | metrics of `home1`, batch `variants` |
| Fig. 6 | `paper/figures.py intervals` | traces of `st_mhsac`, `test_each_interval.csv.gz` |
| Fig. 7 | `paper/figures.py adjustments` | traces of `st_mhsac` and `propose_then_filter` |
| Figs. 8 and 9, Table 8 | `paper/figures.py day calendar`, `paper/conditions.py` (part of `paper/results.py`) | traces of `st_mhsac`, `hybrid_sac-d0.03`, thermostat |
| Fig. 10 | `paper/figures.py command_cost` | metrics of `home1`, batch `command_cost` |
| Fig. 11 | `paper/figures.py homes` | metrics of all homes |
| Fig. 12 | `paper/figures.py curves` | `validation.json` of the batch `main` |
| every number in the text | `paper/results.py` | listed one by one in `paper/results/NUMBERS.md` |

The batches are those of `configs/experiment.yaml`. Give the names of the figures after `--only`, for example
`python -m paper.figures --only overall effects`.

## Training and evaluation from the start

```bash
python -m pipeline.train --method st_mhsac --seed 0 --runs new_runs      # one run
python -m pipeline.evaluate new_runs/home1-st_mhsac-d0.03-s0             # its result on the test weeks
python -m pipeline.references mpc --runs new_runs                        # a controller without learning
python -m pipeline.campaign --runs new_runs --jobs 8                     # everything: 350 trainings, 11 evaluations without learning
python -m paper.results --runs new_runs --out new_results
```

A training of 3 million five-minute steps takes about two to eight hours on one processor core or on a share of a GPU. The runs of the
paper were trained partly on processors and partly on GPUs. The policy that a seed gives depends on the hardware and the version of
PyTorch, so a repeated study agrees with the paper in its statistics, not run by run.

## Data

The inputs in `data/` are all that the simulation reads. The data set <https://doi.org/10.5281/zenodo.25475364> holds the weather
and the tariff as the same files, the characteristics of the homes, and the way to obtain the source files. It is not needed to run
the code.

| Input | File | Source |
|---|---|---|
| weather of 2016 | `weather_merced_2016_1min.csv.gz` | measured, NOAA U.S. Climate Reference Network, Merced, California; `hems-ca-inputs_v1.2.0_core.zip` of the data set |
| tariff of 2016 | `tariff_pge_etou_b_2016_1min.csv.gz` | PG&E tariff sheets, schedule E-TOU option B; same archive |
| homes | `configs/homes/` | NREL ResStock, 2025 Release 1; households 692, 798, 547, 475 and 37 of `households_1000/homes.csv` in `hems-ca-inputs_v1.2.0_multiyear.zip`; thermal parameters fitted to the simulation of each home |
| base demand | `base_load_2018_15min.csv` | same buildings in ResStock (weather year 2018), without heating, cooling, water heating and washing machine; moved by whole days to the weekdays of 2016 |
| occupants | `behavior_2016_daily.csv` | occupancy of the same buildings in ResStock; target temperature and laundry generated with fixed random seeds |
| hot water | `hot_water_2016.csv` | generated from the statistics of IEA SHC Task 26 |

Every home is simulated with the same types of devices, sized for the home. No measured data of real households are used.

## License

Code: MIT (`LICENSE`). Inputs, results and trained policies: CC BY 4.0; the homes and their base demand additionally require
attribution to NREL.
