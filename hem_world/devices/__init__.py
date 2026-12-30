"""Device types of the household; :mod:`hem_world.devices.base` describes the interface."""

from hem_world.devices.base import Device
from hem_world.devices.heat_pump import HeatPump
from hem_world.devices.photovoltaic import Photovoltaic
from hem_world.devices.washing_machine import IndivisibleDevice
from hem_world.devices.water_heater import WaterHeater

# Device key -> type. The key names the ``<key>_ATTRIBUTES`` section of a household and
# prefixes the recorded variables. The meter adds the powers in this order.
DEVICE_TYPES: dict[str, type[Device]] = {
    'AC': HeatPump,
    'EWH': WaterHeater,
    'WM': IndivisibleDevice,
    'PV': Photovoltaic,
}

__all__ = ['DEVICE_TYPES', 'Device', 'HeatPump', 'IndivisibleDevice', 'Photovoltaic', 'WaterHeater']
