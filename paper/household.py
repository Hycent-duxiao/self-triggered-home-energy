"""Tables 2 (the five homes) and 9 (parameters of the main home) from the configuration and the data of the simulator.

    python -m paper.household [--out paper/results]

Output: five_homes.tex (rows of Table 2), household.tex (rows of Table 9), household_note.tex (settings under it) and HOMES.md.
Occupancy, target temperature, laundry and demand are those of the training weeks.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hem_world import load_household
from hem_world.building import Building
from hem_world.data import Data
from hem_world.devices.photovoltaic import Photovoltaic
from pipeline.config import EXPERIMENT, ROOT, load_yaml

# Root mean square error of the indoor-air temperature of the building model against the EnergyPlus simulation of the
# same home, up to 24 h ahead in weeks that the identification did not use; homes 1 to 5, K.
TEMPERATURE_RMSE = (0.460, 0.541, 0.457, 0.458, 0.378)
BUILT, OCCUPANTS = ('1970s', '1960s', '1950s', '1940s', '$<$1940'), (2, 2, 1, 2, 1)      # ResStock, homes 1 to 5


def rows(items) -> str:
    """LaTeX rows; an item is a heading (text,) or (text, unit, value)."""
    lines = []
    for item in items:
        if len(item) == 1:
            lines.append((r'\addlinespace[2pt]' + '\n' if lines else '') + rf'\multicolumn{{3}}{{@{{}}l@{{}}}}{{\textit{{{item[0]}}}}}\\')
        else:
            lines.append(' & '.join(item) + r' \\')
    return '\n'.join(lines) + '\n'


def five_homes(window, split) -> str:
    """LaTeX rows of Table 2, one column per home."""
    columns = []
    for home in range(1, 6):
        config = load_household(f'home{home}')
        data = Data(window, config['MINUTES_PER_TIME_STEP'], 'train', split_config=split, **config['DATA_ATTRIBUTES'])
        steps = data.length - 1
        columns.append([
            BUILT[home - 1], f"{config['BUILDING_ATTRIBUTES']['floor_area_m2']:.0f}", str(OCCUPANTS[home - 1]),
            f'{data.occupancy.to_numpy()[:steps].mean():.2f}', f"{config['AC_ATTRIBUTES']['nominal_power']:.1f}",
            f"{Photovoltaic(**config['PV_ATTRIBUTES']).nominal_power:.1f}", f'{data.base_load.to_numpy()[:steps].mean() * 24:.1f}',
            f"{data.hot_water_draw.to_numpy()[:steps].sum() / (steps * config['MINUTES_PER_TIME_STEP'] / 1440):.0f}",
            f'{TEMPERATURE_RMSE[home - 1]:.2f}'])
    labels = ('Built', 'Floor area (m$^2$)', 'Occupants', 'Occupied time (fraction)', 'AC rated power (kW)', 'PV rated output (kWp)',
              'Base demand (kWh/day)', 'Hot-water draws (L/day)', 'Model error (K)')
    return '\n'.join(' & '.join([label, *cells]) + r' \\' for label, *cells in zip(labels, *columns)) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=ROOT / 'paper' / 'results')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config, experiment = load_household('home1'), load_yaml(EXPERIMENT)
    ac, house, tank = config['AC_ATTRIBUTES'], config['BUILDING_ATTRIBUTES'], config['EWH_ATTRIBUTES']
    pv, washer = config['PV_ATTRIBUTES'], config['WM_ATTRIBUTES']
    b = Building(minutes_per_time_step=config['MINUTES_PER_TIME_STEP'], **house)
    array = Photovoltaic(**pv)
    fast, slow = b.time_constants_hours()

    days = experiment['data']
    window = (days['start_day'] * 1440, (days['start_day'] + days['duration_days']) * 1440)
    split = {'edge_validation_days': days['edge_validation_days'], 'test_days': days['test_days']}
    data = Data(window, config['MINUTES_PER_TIME_STEP'], 'train', split_config=split, **config['DATA_ATTRIBUTES'])
    steps = data.length - 1      # the last row is the right end of the last step
    n_days = steps * config['MINUTES_PER_TIME_STEP'] / 1440
    occupied = data.occupancy.to_numpy()[:steps]
    per_day = pd.Series(data.target_temperature.to_numpy()[:steps].reshape(int(n_days), -1)[:, 0])
    behavior = pd.read_csv(config['DATA_ATTRIBUTES']['human_behavior_path'])
    behavior = behavior[behavior['Home [-]'] == 1].reset_index(drop=True)
    first = days['start_day'] + days['edge_validation_days']
    behavior = behavior.iloc[first:first + int(n_days)]
    tasks = behavior[behavior['Laundry Start [min]'] >= 0]
    water = data.hot_water_draw.to_numpy()[:steps].sum() / n_days
    base = data.base_load.to_numpy()[:steps].mean() * 24
    generation = array.output_power(array.array_irradiance({
        'solar_radiation': data.solar_radiation.to_numpy()[:steps], 'sun_elevation': data.sun_elevation.to_numpy()[:steps],
        'sun_azimuth': data.sun_azimuth.to_numpy()[:steps], 'extraterrestrial': data.extraterrestrial.to_numpy()[:steps]})).mean() * 24

    items = [
        ('Building and AC',),
        ('Floor area / volume', 'm$^2$ / m$^3$',
         f"{house['floor_area_m2']:.0f} / {house['volume_m3']:.0f}"),
        ('Envelope / window area', 'm$^2$',
         f"{house['envelope_area_m2']:.0f} / {house['window_area_m2']:.1f}"),
        ('Air / mass heat capacity $C_{\\mathrm a}$ / $C_{\\mathrm m}$', 'kWh/K',
         f'{b.air_capacity_wh_per_k / 1000:.2f} / {b.mass_capacity_wh_per_k / 1000:.2f}'),
        ('Conductances $K_{\\mathrm{ao}}$ / $K_{\\mathrm{mo}}$ / $K_{\\mathrm{mg}}$ / $K_{\\mathrm{am}}$', 'W/K',
         f'{b.air_outdoor_w_per_k:.0f} / {b.mass_outdoor_w_per_k:.0f} / {b.mass_ground_w_per_k:.0f} / {b.air_mass_w_per_k:.0f}'),
        ('Time constants (fast / slow)', 'h',
         f'{fast:.2f} / {slow:.1f}'),
        ('Window solar heat gain coefficient / base demand released indoors', '--',
         f"{house['window_shgc']:.2f} / {house['appliance_gain_share']:.2f}"),
        ('Occupant sensible gain', 'kW',
         f"{house['occupant_gain_kw']:.3f}"),
        ('AC rated power / cooling capacity $Q_{\\mathrm A}^{\\max}$', 'kW',
         f"{ac['nominal_power']:.2f} / {ac['cooling_capacity']:.2f}"),
        ('Carnot fraction $\\eta_{\\mathrm C}$, cooling / heating', '--',
         f"{ac['carnot_efficiency']:.2f} / {ac['heating_carnot_efficiency']:.2f}"),
        ('Distribution efficiency $\\eta_{\\mathrm D}$, cooling / heating', '--',
         f"{ac['distribution_efficiency']:.2f} / {ac['heating_distribution_efficiency']:.2f}"),
        ('Coil approaches $\\Delta_{\\mathrm{in}}$ / $\\Delta_{\\mathrm{out}}$; maximum COP', 'K; --',
         f"{ac['indoor_coil_approach']:.1f} / {ac['outdoor_coil_approach']:.1f}; {ac['max_cop']:.0f}"),
        ('EWH, WM and PV',),
        ('EWH volume / rated power', 'L / kW',
         f"{tank['volume_l']:.0f} / {tank['nominal_power']:.1f}"),
        ('Tank heat loss $U_{\\mathrm H}$', 'W/K',
         f"{1000 * tank['loss_kw_per_k']:.2f}"),
        ('WM cycle / active power', 'min / kW',
         f"{washer['cycle_duration_minutes']:.0f} / {washer['nominal_power']:.2f}"),
        ('PV area / rated output / performance ratio', 'm$^2$ / kWp / --',
         f"{pv['panel_area']:.1f} / {array.nominal_power:.2f} / {pv['performance_ratio']:.3f}"),
        ('PV tilt / azimuth (clockwise from north)', '$^{\\circ}$',
         f"{pv['tilt']:.0f} / {pv['azimuth']:.0f}"),
        ('Household behavior and demand (training period)',),
        ('Occupied fraction of time', '--',
         f'{occupied.mean():.2f}'),
        ('Daily target temperature mean / SD (range)', '$^{\\circ}$C',
         f'{per_day.mean():.1f} / {per_day.std():.1f} ({per_day.min():g}--{per_day.max():g})'),
        ('Laundry tasks', 'week$^{-1}$',
         f'{len(tasks) / n_days * 7:.1f}'),
        ('Mean allowed waiting time', 'min',
         f"{tasks['Laundry Allowed Waiting Time [min]'].mean():.0f}"),
        ('Hot-water draws', 'L/day',
         f'{water:.0f}'),
        ('Base demand / PV generation', 'kWh/day',
         f'{base:.1f} / {generation:.1f}'),
    ]

    def write(name, text):
        (args.out / name).write_text(text, encoding='utf-8')

    write('five_homes.tex', '% generated by paper/household.py\n' + five_homes(window, split))
    write('household.tex', '% generated by paper/household.py\n' + rows(items))
    start = experiment['initial_state']
    offset, water_range = start['temp_offset_range'], start['water_temperature_range']
    write('household_note.tex',
          '% generated by paper/household.py\n'
          f"Common settings: AC/WM standby power {ac['standby_power']:g} kW; EWH efficiency {tank['efficiency']:g}; "
          f"inlet/ambient/service/maximum water temperatures {tank['inlet_temperature']:g}/{tank['ambient_temperature']:g}/"
          f"{tank['service_temperature']:g}/{tank['max_temperature']:g}$\\,^{{\\circ}}$C; ground temperature "
          f"${house['ground_temperature_mean']:g}\\pm{house['ground_temperature_amplitude']:g}\\,^{{\\circ}}$C over the year; "
          f"PV module efficiency {100 * pv['module_efficiency']:.1f}\\%, no output below {pv['min_solar_radiation']:g}\\,W/m$^2$; "
          f"terminal accounting price $p_{{\\mathrm b}}={config['EWH_SETTLEMENT_PRICE_PER_KWH']:g}$ cent/kWh; at most "
          f"{washer['max_pending_jobs']} pending laundry tasks. Each episode starts from an indoor-air temperature that deviates from the "
          f"target by a value drawn from $U[{offset[0]:g},{offset[1]:g}]$\\,K, an equal building-mass temperature, a tank "
          f"temperature drawn from $U[{water_range[0]:g},{water_range[1]:g}]\\,^{{\\circ}}$C, and the current command "
          f"\\cmdlabel{{OFF}} for every device.\n")

    water = pd.read_csv(config['DATA_ATTRIBUTES']['hot_water_path']).groupby('Home [-]')['Volume [L]'].sum() / 366
    lines = ['# The five homes', '', 'Generated by `paper/household.py`.', '',
             '| Home | ResStock 2025 building | Floor area (m²) | Hot water (L/day, mean of 2016) | AC rated power (kW) | '
             'Temperature RMSE against EnergyPlus (K) |', '|' + ' --- |' * 6]
    for home in range(1, 6):
        path = ROOT / 'configs' / 'homes' / f'home{home}.yaml'
        building = path.read_text().split('building ')[1].split(')')[0].replace(' (', ': ')
        this = load_household(f'home{home}')
        lines.append(f"| {home}{' (main home)' if home == 1 else ''} | {building} | {this['BUILDING_ATTRIBUTES']['floor_area_m2']:.0f} | "
                     f"{water[home]:.0f} | {this['AC_ATTRIBUTES']['nominal_power']:.2f} | {TEMPERATURE_RMSE[home - 1]:.2f} |")
    delta = experiment['study']['delta']
    lines += ['', f"Deadband of the main home: {1000 * delta * ac['nominal_power']:.0f} W for the AC and "
              f"{1000 * delta * tank['nominal_power']:.0f} W for the EWH ({100 * delta:.0f} % of the rated power)."]
    write('HOMES.md', '\n'.join(lines) + '\n')
    print(f'five_homes.tex, household.tex, household_note.tex and HOMES.md written to {args.out}')


if __name__ == '__main__':
    main()
