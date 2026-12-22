import numpy as np
from inspect import unwrap
from scipy.signal import medfilt
from collections import OrderedDict
import re
import sys

from omas import *
from omas.omas_utils import printd, printe
from omas.machine_mappings._common import *
from uncertainties import unumpy
from omas.utilities.machine_mapping_decorator import machine_mapping_function
from omas.omas_core import ODS
from omas.omas_structure import add_extra_structures
from omas.omas_physics import omas_environment, cocos_transform


__all__ = []
__regression_arguments__ = {'__all__': __all__}

# ================================
@machine_mapping_function(__regression_arguments__, pulse=133221)
def gas_injection_hardware(ods, pulse):
    """
    Loads DIII-D gas injectors hardware geometry

    R and Z are from the tips of the arrows in puff_loc.pro; phi from angle listed in labels in puff_loc.pro .
    I recorded the directions of the arrows on the EFITviewer overlay, but I don't know how to include them in IMAS, so
    I commented them out.

    Warning: changes to gas injector configuration with time are not yet included. This is just the best picture I could
    make of the 2018 configuration.

    Data sources:
    EFITVIEWER: iris:/fusion/usc/src/idl/efitview/diagnoses/DIII-D/puff_loc.pro accessed 2018 June 05, revised 20090317
    DIII-D webpage: https://diii-d.gat.com/diii-d/Gas_Schematic accessed 2018 June 05
    DIII-D wegpage: https://diii-d.gat.com/diii-d/Gas_PuffLocations accessed 2018 June 05
    """
    if pulse < 100775:
        warnings.warn('DIII-D Gas valve locations not applicable for pulses earlier than 100775 (2000 JAN 17)')

    ip = 0
    iv = 0

    def pipe_copy(pipe_in):
        pipe_out = ods['gas_injection']['pipe'][ip]
        for field in ['name', 'exit_position.r', 'exit_position.z', 'exit_position.phi', 'second_point.r', 'second_point.z', 'second_point.phi']:
            if field in pipe_in:
                pipe_out[field] = pipe_in[field]
        return

    # PFX1
    valve_pfx1 = ods['gas_injection']['valve'][iv]
    valve_pfx1['identifier'] = 'PFX1'
    valve_pfx1['pipe_indices'] = []
    for angle in [12, 139, 259]:  # degrees, DIII-D hardware left handed coords
        pipe_pfx1 = ods['gas_injection']['pipe'][ip]
        pipe_pfx1['name'] = 'PFX1_{:03d}'.format(angle)
        pipe_pfx1['exit_position']['r'] = 1.286  # m
        pipe_pfx1['exit_position']['z'] = 1.279  # m
        pipe_pfx1['exit_position']['phi'] = -np.pi / 180.0 * angle  # radians, right handed
        pipe_pfx1['valve_indices'] = [iv]
        valve_pfx1['pipe_indices'] = np.append(valve_pfx1['pipe_indices'], [ip])
        dr = -1.116 + 1.286
        dz = -1.38 + 1.279
        # pipea['exit_position']['direction'] = 180/np.pi * tan(dz/dr) if dr != 0 else 90 * sign(dz)
        pipe_pfx1['second_point']['phi'] = pipe_pfx1['exit_position']['phi']
        pipe_pfx1['second_point']['r'] = pipe_pfx1['exit_position']['r'] + dr
        pipe_pfx1['second_point']['z'] = pipe_pfx1['exit_position']['z'] + dz
        ip += 1
    iv += 1

    # PFX2 injects at the same poloidal locations as PFX1, but at different toroidal angles
    valve_pfx2 = ods['gas_injection']['valve'][iv]
    valve_pfx2['identifier'] = 'PFX2'
    valve_pfx2['pipe_indices'] = []
    for angle in [79, 199, 319]:  # degrees, DIII-D hardware left handed coords
        pipe_copy(pipe_pfx1)
        pipe_pfx2 = ods['gas_injection']['pipe'][ip]
        pipe_pfx2['name'] = 'PFX2_{:03d}'.format(angle)
        pipe_pfx2['exit_position']['phi'] = -np.pi / 180.0 * angle  # rad
        pipe_pfx2['valve_indices'] = [iv]
        valve_pfx2['pipe_indices'] = np.append(valve_pfx2['pipe_indices'], [ip])
        pipe_pfx2['second_point']['phi'] = pipe_pfx2['exit_position']['phi']
        ip += 1
    iv += 1

    # GAS A
    valvea = ods['gas_injection']['valve'][iv]
    valvea['identifier'] = 'GASA'
    valvea['pipe_indices'] = [ip]
    pipea = ods['gas_injection']['pipe'][ip]
    pipea['name'] = 'GASA_300'
    pipea['exit_position']['r'] = 1.941  # m
    pipea['exit_position']['z'] = 1.01  # m
    pipea['exit_position']['phi'] = -np.pi / 180.0 * 300  # rad
    pipea['valve_indices'] = [iv]
    # pipea['exit_position']['direction'] = 270.  # degrees, giving dir of pipe leading towards injector, up is 90
    pipea['second_point']['phi'] = pipea['exit_position']['phi']
    pipea['second_point']['r'] = pipea['exit_position']['r']
    pipea['second_point']['z'] = pipea['exit_position']['z'] - 0.01
    ip += 1
    iv += 1

    # GAS B injects in the same place as GAS A
    valveb = ods['gas_injection']['valve'][iv]
    valveb['identifier'] = 'GASB'
    valveb['pipe_indices'] = [ip]
    pipe_copy(pipea)
    pipeb = ods['gas_injection']['pipe'][ip]
    pipeb['name'] = 'GASB_300'
    pipeb['valve_indices'] = [iv]
    ip += 1
    iv += 1

    # GAS C
    valvec = ods['gas_injection']['valve'][iv]
    valvec['identifier'] = 'GASC'
    valvec['pipe_indices'] = [ip]
    pipec = ods['gas_injection']['pipe'][ip]
    pipec['name'] = 'GASC_000'
    pipec['exit_position']['r'] = 1.481  # m
    pipec['exit_position']['z'] = -1.33  # m
    pipec['exit_position']['phi'] = -np.pi / 180.0 * 0
    pipec['valve_indices'] = [iv, iv + 5]
    # pipec['exit_position']['direction'] = 90.  # degrees, giving direction of pipe leading towards injector
    pipec['second_point']['phi'] = pipec['exit_position']['phi']
    pipec['second_point']['r'] = pipec['exit_position']['r']
    pipec['second_point']['z'] = pipec['exit_position']['z'] + 0.01
    ip += 1
    iv += 1

    # GAS D injects at the same poloidal location as GAS A, but at a different toroidal angle.
    # There is a GASD piezo valve that splits into four injectors, all of which have their own gate valves and can be
    # turned on/off independently. Normally, only one would be used at at a time.
    valved = ods['gas_injection']['valve'][iv]
    valved['identifier'] = 'GASD'  # This is the piezo name
    valved['pipe_indices'] = [ip]
    pipe_copy(pipea)
    piped = ods['gas_injection']['pipe'][ip]
    piped['name'] = 'GASD_225'  # This is the injector name
    piped['exit_position']['phi'] = -np.pi / 180.0 * 225
    piped['valve_indices'] = [iv]
    piped['second_point']['phi'] = piped['exit_position']['phi']
    ip += 1

    # Spare 225 is an extra branch of the GASD line after the GASD piezo
    pipe_copy(piped)
    pipes225 = ods['gas_injection']['pipe'][ip]
    pipes225['name'] = 'Spare_225'  # This is the injector name
    pipes225['valve_indices'] = [iv]  # Seems right, but previous unset
    valved['pipe_indices'] = np.append(valved['pipe_indices'], [ip])
    ip += 1

    # RF_170 and RF_190: gas ports near the 180 degree antenna, on the GASD line
    for angle in [170, 190]:
        pipe_rf = ods['gas_injection']['pipe'][ip]
        pipe_rf['name'] = 'RF_{:03d}'.format(angle)
        pipe_rf['exit_position']['r'] = 2.38  # m
        pipe_rf['exit_position']['z'] = -0.13  # m
        pipe_rf['exit_position']['phi'] = -np.pi / 180.0 * angle  # rad
        pipe_rf['valve_indices'] = [iv]
        valved['pipe_indices'] = np.append(valved['pipe_indices'], [ip])
        # pipe_rf['exit_position']['direction'] = 180.  # degrees, giving dir of pipe leading towards injector, up is 90
        pipe_rf['second_point']['phi'] = pipe_rf['exit_position']['phi']
        pipe_rf['second_point']['r'] = pipe_rf['exit_position']['r'] + 0.1
        pipe_rf['second_point']['z'] = pipe_rf['exit_position']['z']
        ip += 1
    iv += 1

    # GAS E
    valvee = ods['gas_injection']['valve'][iv]
    valvee['identifier'] = 'GASE'
    valvee['pipe_indices'] = [ip - 5]
    iv += 1

    # DRDP
    valved = ods['gas_injection']['valve'][iv]
    valved['identifier'] = 'DRDP'
    valved['pipe_indices'] = [ip]
    pipe_copy(piped)
    piped = ods['gas_injection']['pipe'][ip]
    piped['name'] = 'DRDP_225'
    piped['valve_indices'] = [iv]
    ip += 1
    iv += 1

    # UOB
    valve_uob = ods['gas_injection']['valve'][iv]
    valve_uob['identifier'] = 'UOB'
    valve_uob['pipe_indices'] = []
    for angle in [45, 165, 285]:
        pipe_uob = ods['gas_injection']['pipe'][ip]
        pipe_uob['name'] = 'UOB_{:03d}'.format(angle)
        pipe_uob['exit_position']['r'] = 1.517  # m
        pipe_uob['exit_position']['z'] = 1.267  # m
        pipe_uob['exit_position']['phi'] = -np.pi / 180.0 * angle
        pipe_uob['valve_indices'] = [iv]
        valve_uob['pipe_indices'] = np.append(valve_uob['pipe_indices'], [ip])
        # pipe_uob['exit_position']['direction'] = 270.  # degrees, giving dir of pipe leading to injector, up is 90
        pipe_uob['second_point']['phi'] = pipe_uob['exit_position']['phi']
        pipe_uob['second_point']['r'] = pipe_uob['exit_position']['r']
        pipe_uob['second_point']['z'] = pipe_uob['exit_position']['z'] - 0.01
        ip += 1
    iv += 1

    # LOB1
    valve_lob1 = ods['gas_injection']['valve'][iv]
    valve_lob1['identifier'] = 'LOB1'
    valve_lob1['pipe_indices'] = []
    for angle in [30, 120]:
        pipe_lob1 = ods['gas_injection']['pipe'][ip]
        pipe_lob1['name'] = 'LOB1_{:03d}'.format(angle)
        pipe_lob1['exit_position']['r'] = 1.941  # m
        pipe_lob1['exit_position']['z'] = -1.202  # m
        pipe_lob1['exit_position']['phi'] = -np.pi / 180.0 * angle
        pipe_lob1['valve_indices'] = [iv]
        valve_lob1['pipe_indices'] = np.append(valve_lob1['pipe_indices'], [ip])
        # pipe_lob1['exit_position']['direction'] = 180.  # degrees, giving dir of pipe leading to injector; up is 90
        pipe_lob1['second_point']['phi'] = pipe_lob1['exit_position']['phi']
        pipe_lob1['second_point']['r'] = pipe_lob1['exit_position']['r'] + 0.1
        pipe_lob1['second_point']['z'] = pipe_lob1['exit_position']['z']
        ip += 1

    # Spare 75 is an extra branch of the GASC line after the LOB1 piezo
    pipes75 = ods['gas_injection']['pipe'][ip]
    pipes75['name'] = 'Spare_075'
    pipes75['exit_position']['r'] = 2.249  # m (approximate / estimated from still image)
    pipes75['exit_position']['z'] = -0.797  # m (approximate / estimated from still image)
    pipes75['exit_position']['phi'] = np.pi / 180.0 * 75  # degrees, DIII-D hardware left handed coords
    pipes75['valve_indices'] = [iv]
    valve_lob1['pipe_indices'] = np.append(valve_lob1['pipe_indices'], [ip])
    # pipes75['exit_position']['direction'] = 180.  # degrees, giving direction of pipe leading towards injector
    pipes75['second_point']['phi'] = pipes75['exit_position']['phi']
    pipes75['second_point']['r'] = pipes75['exit_position']['r'] + 0.1
    pipes75['second_point']['z'] = pipes75['exit_position']['z']
    ip += 1

    # RF_010 & 350
    for angle in [10, 350]:
        pipe_rf_lob1 = ods['gas_injection']['pipe'][ip]
        pipe_rf_lob1['name'] = 'RF_{:03d}'.format(angle)
        pipe_rf_lob1['exit_position']['r'] = 2.38  # m
        pipe_rf_lob1['exit_position']['z'] = -0.13  # m
        pipe_rf_lob1['exit_position']['phi'] = -np.pi / 180.0 * angle
        pipe_rf_lob1['valve_indices'] = [iv]
        valve_lob1['pipe_indices'] = np.append(valve_lob1['pipe_indices'], [ip])
        # pipe_rf_lob1['exit_position']['direction'] = 180.  # degrees, giving dir of pipe leading to injector; up is 90
        pipe_rf_lob1['second_point']['phi'] = pipe_rf_lob1['exit_position']['phi']
        pipe_rf_lob1['second_point']['r'] = pipe_rf_lob1['exit_position']['r'] + 0.1
        pipe_rf_lob1['second_point']['z'] = pipe_rf_lob1['exit_position']['z']
        ip += 1
    iv += 1

    # DiMES chimney
    valve_dimesc = ods['gas_injection']['valve'][iv]
    valve_dimesc['identifier'] = '240R-2'
    # valve_dimesc['name'] = '240R-2 (PCS use GASD)' # dynamic loading fails when names are not defined for all valves
    valve_dimesc['pipe_indices'] = [ip, ip + 1]
    pipe_dimesc = ods['gas_injection']['pipe'][ip]
    pipe_dimesc['name'] = 'DiMES_Chimney_165'
    pipe_dimesc['exit_position']['r'] = 1.481  # m
    pipe_dimesc['exit_position']['z'] = -1.33  # m
    pipe_dimesc['exit_position']['phi'] = -np.pi / 180.0 * 165
    pipe_dimesc['valve_indices'] = [iv]
    # pipe_dimesc['exit_position']['direction'] = 90.  # degrees, giving dir of pipe leading towards injector, up is 90
    pipe_dimesc['second_point']['phi'] = pipe_dimesc['exit_position']['phi']
    pipe_dimesc['second_point']['r'] = pipe_dimesc['exit_position']['r']
    pipe_dimesc['second_point']['z'] = pipe_dimesc['exit_position']['z'] + 0.01
    ip += 1

    # CPBOT
    pipe_cpbot = ods['gas_injection']['pipe'][ip]
    pipe_cpbot['name'] = 'CPBOT_150'
    pipe_cpbot['exit_position']['r'] = 1.11  # m
    pipe_cpbot['exit_position']['z'] = -1.33  # m
    pipe_cpbot['exit_position']['phi'] = -np.pi / 180.0 * 150
    pipe_cpbot['valve_indices'] = [iv]
    # pipe_cpbot['exit_position']['direction'] = 0.  # degrees, giving dir of pipe leading towards injector, up is 90
    pipe_cpbot['second_point']['phi'] = pipe_cpbot['exit_position']['phi']
    pipe_cpbot['second_point']['r'] = pipe_cpbot['exit_position']['r'] - 0.1
    pipe_cpbot['second_point']['z'] = pipe_cpbot['exit_position']['z']
    ip += 1
    iv += 1

    # LOB2 injects at the same poloidal locations as LOB1, but at different toroidal angles
    valve_lob2 = ods['gas_injection']['valve'][iv]
    valve_lob2['identifier'] = 'LOB2'
    valve_lob2['pipe_indices'] = []
    for angle in [210, 300]:
        pipe_copy(pipe_lob1)
        pipe_lob2 = ods['gas_injection']['pipe'][ip]
        pipe_lob2['name'] = 'LOB2_{:03d}'.format(angle)
        pipe_lob2['exit_position']['phi'] = -np.pi / 180.0 * angle  # degrees, DIII-D hardware left handed coords
        pipe_lob2['valve_indices'] = [iv]
        valve_lob2['pipe_indices'] = np.append(valve_lob2['pipe_indices'], [ip])
        pipe_lob2['second_point']['phi'] = pipe_lob2['exit_position']['phi']
        ip += 1

    # Dimes floor tile 165
    pipe_copy(pipec)
    pipe_dimesf = ods['gas_injection']['pipe'][ip]
    pipe_dimesf['name'] = 'DiMES_Tile_160'
    pipe_dimesf['exit_position']['phi'] = -np.pi / 180.0 * 165
    pipe_dimesf['valve_indices'] = [iv]
    valve_lob2['pipe_indices'] = np.append(valve_lob2['pipe_indices'], [ip])
    pipe_dimesf['second_point']['phi'] = pipe_dimesf['exit_position']['phi']
    ip += 1

    # RF COMB
    pipe_rfcomb = ods['gas_injection']['pipe'][ip]
    pipe_rfcomb['name'] = 'RF_COMB_'
    pipe_rfcomb['exit_position']['r'] = 2.38  # m
    pipe_rfcomb['exit_position']['z'] = -0.13  # m
    pipe_rfcomb['exit_position']['phi'] = np.nan  # Unknown, sorry
    pipe_rfcomb['valve_indices'] = [iv]
    valve_lob2['pipe_indices'] = np.append(valve_lob2['pipe_indices'], [ip])
    # pipe_rfcomb['exit_position']['direction'] = 180.  # degrees, giving dir of pipe leading towards injector, up is 90
    pipe_rfcomb['second_point']['phi'] = pipe_rfcomb['exit_position']['phi']
    pipe_rfcomb['second_point']['r'] = pipe_rfcomb['exit_position']['r'] + 0.1
    pipe_rfcomb['second_point']['z'] = pipe_rfcomb['exit_position']['z']
    ip += 1

    # RF307
    pipe_rf307 = ods['gas_injection']['pipe'][ip]
    pipe_rf307['name'] = 'RF_307'
    pipe_rf307['exit_position']['r'] = 2.38  # m
    pipe_rf307['exit_position']['z'] = -0.13  # m
    pipe_rf307['exit_position']['phi'] = -np.pi / 180.0 * 307
    pipe_rf307['valve_indices'] = [iv]
    valve_lob2['pipe_indices'] = np.append(valve_lob2['pipe_indices'], [ip])
    # pipe_rf307['exit_position']['direction'] = 180.  # degrees, giving dir of pipe leading towards injector, up is 90
    pipe_rf307['second_point']['phi'] = pipe_rf307['exit_position']['phi']
    pipe_rf307['second_point']['r'] = pipe_rf307['exit_position']['r'] + 0.1
    pipe_rf307['second_point']['z'] = pipe_rf307['exit_position']['z']
    ip += 1

    # RF260
    pipe_rf260 = ods['gas_injection']['pipe'][ip]
    pipe_rf260['name'] = 'RF_260'
    pipe_rf260['exit_position']['r'] = 2.38  # m
    pipe_rf260['exit_position']['z'] = 0.14  # m
    pipe_rf260['exit_position']['phi'] = -np.pi / 180.0 * 260
    pipe_rf260['valve_indices'] = [iv]  # Seems to have been removed. May have been on LOB2, though.
    valve_lob2['pipe_indices'] = np.append(valve_lob2['pipe_indices'], [ip])
    # pipe_rf260['exit_position']['direction'] = 180.  # degrees, giving dir of pipe leading towards injector, up is 90
    pipe_rf260['second_point']['phi'] = pipe_rf260['exit_position']['phi']
    pipe_rf260['second_point']['r'] = pipe_rf260['exit_position']['r'] + 0.1
    pipe_rf260['second_point']['z'] = pipe_rf260['exit_position']['z']
    ip += 1
    iv += 1

    # GAS H injects in the same place as GAS C
    valveh = ods['gas_injection']['valve'][iv]
    valveh['identifier'] = '???'  # This one's not on the manifold schematic
    valveh['pipe_indices'] = [ip]
    pipe_copy(pipec)
    pipeh = ods['gas_injection']['pipe'][ip]
    pipeh['name'] = 'GASH_000'
    pipeh['valve_indices'] = [iv]
    ip += 1
    iv += 1

    # GAS I injects in the same place as GAS C
    valvei = ods['gas_injection']['valve'][iv]
    valvei['identifier'] = '???'  # This one's not on the manifold schematic
    valvei['pipe_indices'] = [ip]
    pipe_copy(pipec)
    pipei = ods['gas_injection']['pipe'][ip]
    pipei['name'] = 'GASI_000'
    pipei['valve_indices'] = [iv]
    ip += 1
    iv += 1

    # GAS J injects in the same place as GAS D
    valvej = ods['gas_injection']['valve'][iv]
    valvej['identifier'] = '???'  # This one's not on the manifold schematic
    valvej['pipe_indices'] = [ip]
    pipe_copy(piped)
    pipej = ods['gas_injection']['pipe'][ip]
    pipej['name'] = 'GASJ_225'
    pipej['valve_indices'] = [iv]
    ip += 1
    iv += 1

    # CPMID
    valve_cpmid = ods['gas_injection']['valve'][iv]
    valve_cpmid['identifier'] = '???'  # This one's not on the manifold schematic
    valve_cpmid['pipe_indices'] = [ip]
    pipe_cpmid = ods['gas_injection']['pipe'][ip]
    pipe_cpmid['name'] = 'CPMID'
    pipe_cpmid['exit_position']['r'] = 0.9  # m
    pipe_cpmid['exit_position']['z'] = -0.2  # m
    pipe_cpmid['exit_position']['phi'] = np.nan  # Unknown, sorry
    pipe_cpmid['valve_indices'] = [iv]
    # pipe_cpmid['exit_position']['direction'] = 0.  # degrees, giving dir of pipe leading towards injector, up is 90
    pipe_cpmid['second_point']['phi'] = pipe_cpmid['exit_position']['phi']
    pipe_cpmid['second_point']['r'] = pipe_cpmid['exit_position']['r'] - 0.1
    pipe_cpmid['second_point']['z'] = pipe_cpmid['exit_position']['z']
    ip += 1
    iv += 1
    return ods


# ================================
@machine_mapping_function(__regression_arguments__, pulse=133221)
def pf_active_hardware(ods, pulse):
    r"""
    Loads DIII-D tokamak poloidal field coil hardware geometry

    :param ods: ODS instance
    """

    filename = support_filenames('d3d', 'mhdin_ods.json', pulse)
    tmp_ods = ODS()
    tmp_ods.load(filename)
    ods["pf_active"] = tmp_ods["pf_active"].copy()

    coil_names = [
        'ECOILA',
        'ECOILB',
        'E567UP',
        'E567DN',
        'E89DN',
        'E89UP',
        'F1A',
        'F2A',
        'F3A',
        'F4A',
        'F5A',
        'F6A',
        'F7A',
        'F8A',
        'F9A',
        'F1B',
        'F2B',
        'F3B',
        'F4B',
        'F5B',
        'F6B',
        'F7B',
        'F8B',
        'F9B',
    ]
    for k, fcid in enumerate(coil_names):
        ods['pf_active.coil'][k]['name'] = fcid
        ods['pf_active.coil'][k]['identifier'] = fcid
        ods['pf_active.coil'][k]['element.0.name'] = fcid
        ods['pf_active.coil'][k]['element.0.identifier'] = fcid
        if k < 6:
            # `flux` function
            ods['pf_active.coil'][k]["function.0.index"] = 0
        else:
            # `shaping` function
            ods['pf_active.coil'][k]["function.0.index"] = 1
    return ods


def efit_digitizer_counts(pulse):
    """
    Number of digitizer counts in EFIT's uncertainty floor of the magnetics and coil currents (EFIT's vbit)

    EFIT sets vbit = 80 for shots after 152000 and keeps its default 10 before (setup_data_fetch.F90).
    The magnetics digitizers moved from 12-bit to 16-bit words between shots 150000 and 151500, which made
    one count about 8x smaller in physical units, so 80 counts after the upgrade are the floor of 10 before it.

    :param pulse: shot number

    :return: number of digitizer counts, to multiply with the physical unit of one count, header[3] * header[4]
    """
    return 80 if pulse > 152000 else 10


@machine_mapping_function(__regression_arguments__, pulse=133221)
def pf_active_coil_current_data(ods, pulse):
    # get pf_active hardware description --without-- placing the data in this ods
    # use `unwrap` to avoid calling `@machine_mapping_function` of `pf_active_hardware`
    ods1 = ODS()
    unwrap(pf_active_hardware)(ods1, pulse)

    # fetch the actual pf_active currents data
    with omas_environment(ods, cocosio=7):
        fetch_assign(
            ods,
            ods1,
            pulse,
            channels='pf_active.coil',
            identifier='pf_active.coil.{channel}.identifier',
            time='pf_active.coil.{channel}.current.time',
            data='pf_active.coil.{channel}.current.data',
            validity=None,
            mds_server='d3d',
            mds_tree='D3D',
            tdi_expression='ptdata2("{signal}",{pulse})',
            time_norm=0.001,
            data_norm=1.0,
            homogeneous_time=False,
        )

        # fetch uncertainties
        TDIs = {}
        for k in ods1['pf_active.coil']:
            identifier = ods1[f'pf_active.coil.{k}.identifier'].upper()
            TDIs[identifier] = f'pthead2("{identifier}",{pulse}), __rarray'

        provider = ods.get_mds_provider('d3d')
        data = provider.raw(None, pulse, TDIs)
        for k in ods1['pf_active.coil']:
            identifier = ods1[f'pf_active.coil.{k}.identifier'].upper()
            nt = len(ods[f'pf_active.coil.{k}.current.data'])
            ods[f'pf_active.coil.{k}.current.data_error_upper'] = abs(data[identifier][3] * data[identifier][4]) * np.ones(nt) * efit_digitizer_counts(pulse)

        # IMAS stores the current per turn, and the DIII-D F-coil PTDATA signals already are the per-turn
        # (power-supply) current: the amp-turns are PTDATA * turns_with_sign, so no division is applied here.
        # A free-boundary refit of the EFIT02 boundary (shot 200000, t = 3.04 s) needs F6A = -227.7 kA-turns
        # = -4.14 kA * 55, i.e. the undivided PTDATA (-4.12 kA); divided values are 55-58x too small.
        for channel in ods1['pf_active.coil']:
            if f'pf_active.coil.{channel}.current.data' not in ods:
                print(f'WARNING: pf_active.coil[{channel}].current.data is missing')
    return ods


# ================================
@machine_mapping_function(__regression_arguments__, pulse=133221)
def coils_non_axisymmetric_hardware(ods, pulse):
    r"""
    Loads DIII-D tokamak non_axisymmetric field coil hardware geometry

    :param ods: ODS instance
    """

    coil_names = []
    for compfile in ['ccomp', 'icomp']:
        comp = get_support_file(D3DCompfile, support_filenames('d3d', compfile, pulse))
        compshot = -1
        for shot in comp:
            if pulse > compshot:
                compshot = shot
                break
        coil_names += list(comp[compshot].keys())

    for k, fcid in enumerate(coil_names):
        ods['coils_non_axisymmetric.coil'][k]['name'] = fcid
        ods['coils_non_axisymmetric.coil'][k]['identifier'] = fcid
    return ods

@machine_mapping_function(__regression_arguments__, pulse=133221)
def coils_non_axisymmetric_current_data(ods, pulse):
    # get pf_active hardware description --without-- placing the data in this ods
    # use `unwrap` to avoid calling `@machine_mapping_function` of `pf_active_hardware`
    ods1 = ODS()
    unwrap(coils_non_axisymmetric_hardware)(ods1, pulse)

    # fetch the actual pf_active currents data
    with omas_environment(ods):
        fetch_assign(
            ods,
            ods1,
            pulse,
            channels='coils_non_axisymmetric.coil',
            identifier='coils_non_axisymmetric.coil.{channel}.identifier',
            time='coils_non_axisymmetric.coil.{channel}.current.time',
            data='coils_non_axisymmetric.coil.{channel}.current.data',
            validity=None,
            mds_server='d3d',
            mds_tree='D3D',
            tdi_expression='ptdata2("{signal}",{pulse})',
            time_norm=0.001,
            data_norm=1.0,
        )
    return ods


# ================================
@machine_mapping_function(__regression_arguments__, pulse=170325)
def ec_launcher_active_hardware(ods, pulse):
    from omas.omas_core import CodeParameters
    import re
    setup = '.ECH.'
    
    # We need three queries in order to retrieve only the fields we need
    
    # First the amount of systems in use
    provider = ods.get_mds_provider('d3d')
    query = {'NUM_SYSTEMS': setup + 'NUM_SYSTEMS'}
    num_systems = provider.raw('RF', pulse, query)['NUM_SYSTEMS']
    try:
        system_max = num_systems + 1
    except:
        return

    # we use last time of EFIT01 to trim data
    query = {'ip_time': '\\EFIT01::TOP.RESULTS.GEQDSK.GTIME'}
    last_time = provider.raw('EFIT01', pulse, query)['ip_time'][-1]/1000.

    # Second query the used systems to resolve the gyrotron names
    query = {}
    for system_no in range(1, system_max):
        cur_system = f'SYSTEM_{system_no}.'
        query[f'GYROTRON_{system_no}'] = setup + cur_system + 'GYROTRON.NAME'
        query[f'FREQUENCY_{system_no}'] = setup + cur_system + 'GYROTRON.FREQUENCY'
        for field in ['LAUNCH_R', 'LAUNCH_Z', 'PORT']:
            query[field + f'_{system_no}'] = setup + cur_system + f'ANTENNA.{field}'
        query["DISPERSION" + f'_{system_no}'] = setup + cur_system + f'ANTENNA.DISPERSION'
        query["GB_RCURVE" + f'_{system_no}'] = setup + cur_system + f'ANTENNA.GB_RCURVE'
        query["GB_WAIST" + f'_{system_no}'] = setup + cur_system + f'ANTENNA.GB_WAIST'
    systems = provider.raw('RF', pulse, query)

    # Final, third query now that we have resolved all the TDIs related to gyrotron names
    query = {}
    gyrotron_names = []
    for system_no in range(1, system_max):
        if len(systems[f'GYROTRON_{system_no}']) == 0:
            """
            If nothing is connected to this system the gyrotron name is blank.
            """
            continue
        gyrotron = systems[f'GYROTRON_{system_no}']
        gyrotron_names.append(gyrotron)
        gyr = gyrotron.upper()
        gyr = gyr[:3]
        for field in ['STAT', 'XMFRAC', 'FPWRC', 'AZIANG', 'POLANG']:
            query[field + f'_{system_no}'] = setup + f'{gyrotron.upper()}.EC{gyr}{field}'
            if field in ['FPWRC', 'AZIANG']:
                query["TIME_" + field + f'_{system_no}'] = "dim_of(" + query[field + f'_{system_no}'] + "+01) / 1E3"
    gyrotrons = provider.raw('RF', pulse, query)

    # assign data to ODS
    b_half = []
    for system_no in range(1, system_max):
        system_index = system_no - 1
        if gyrotrons[f'STAT_{system_no}'] == 0:
            continue
        b_half.append(systems["DISPERSION" + f'_{system_no}'])
        beam = ods['ec_launchers.beam'][system_index]
        time = np.atleast_1d(gyrotrons[f'TIME_AZIANG_{system_no}'])
        if len(time) == 1:
            beam['time'] = np.atleast_1d(0)
        else:
            beam['time'] = time
        ntime = len(beam['time'])
        phi_tor = np.atleast_1d(np.deg2rad(gyrotrons[f'AZIANG_{system_no}'] - 180.0))
        theta_pol = np.atleast_1d(np.deg2rad(gyrotrons[f'POLANG_{system_no}'] - 90.0))
        if len(phi_tor) == 1 and len(phi_tor) != len(time):
            phi_tor = np.ones(len(time)) * phi_tor[0]
        if len(theta_pol) == 1 and len(theta_pol) != len(time):
            theta_pol = np.ones(len(time)) * theta_pol[0]
        beam['steering_angle_tor'] = -np.arcsin(np.cos(theta_pol)*np.sin(phi_tor))
        beam['steering_angle_pol'] = np.arctan2(np.tan(theta_pol), np.cos(phi_tor))

        beam['identifier'] = beam['name'] = gyrotron_names[system_index]

        beam['launching_position.r'] = np.atleast_1d(systems[f'LAUNCH_R_{system_no}'])[0] * np.ones(ntime)
        beam['launching_position.z'] = np.atleast_1d(systems[f'LAUNCH_Z_{system_no}'])[0] * np.ones(ntime)

        phi = np.deg2rad(float(re.sub(r'[^0-9.+]', '', systems[f'PORT_{system_no}']).split('+')[0]))
        beam['launching_position.phi'] = phi * np.ones(ntime)

        beam['frequency.time'] = np.atleast_1d(0)
        if isinstance(systems[f'FREQUENCY_{system_no}'], Exception):
            beam['frequency.data'] = np.ones(beam['frequency.time'].shape) * 110e9 # old shots did not record the frequency, since they were all at 110 GHz
        else:
            beam['frequency.data'] = np.atleast_1d(systems[f'FREQUENCY_{system_no}'])

        beam['power_launched.time'] = np.atleast_1d(gyrotrons[f'TIME_FPWRC_{system_no}'])
        beam['power_launched.data'] = np.atleast_1d(gyrotrons[f'FPWRC_{system_no}'])

        xfrac = gyrotrons[f'XMFRAC_{system_no}']
        if isinstance(xfrac, Exception):
            beam['mode'] = -1 # assume X-mode if XMFRAC is not recorded
            beam['o_mode_fraction'] = np.zeros(beam['time'].shape)
        else:
            beam['mode'] = int(np.round(1.0 - 2.0 * max(np.atleast_1d(xfrac))))
            beam['o_mode_fraction'] = 1.0 - xfrac
            
        beam['phase.angle'] = np.zeros(ntime)
        beam['phase.curvature'] = np.zeros([2, ntime])
        beam['spot.angle'] = np.zeros(ntime)
        # The spot size and radius are computed using the evolution formula for Gaussian beams
        # see: https://en.wikipedia.org/wiki/Gaussian_beam#Beam_waist
        # Try values from MDSplus first:
        try:
            # DIII-D uses negative for divergent which corresponds to a positive sign in IMAS
            beam['phase.curvature'][:] = -1.0/systems["GB_RCURVE" + f'_{system_no}']
            beam['spot.size'] = np.zeros([2, ntime])
            beam['spot.size'][0,:] = systems["GB_WAIST" + f'_{system_no}']
            beam['spot.size'][1,:] = systems["GB_WAIST" + f'_{system_no}']
        except Exception:
            # Use defaults if data not available
            # The beam is divergent because the beam waist is focused on to the final launching mirror.
            # The values of the ECRH group are the beam waist w_0 = 1.72 cm and
            # the beam is focused onto the mirror meaning that it is paraxial at the launching point.
            # Hence, the inverse curvature radius is zero
            # Notably the ECRH beams are astigmatic in reality so this is just an approximation
            beam['spot.size'] = 0.0172 * np.ones([2, ntime])

    # bhalf is the fake diffration ray divergence that TORAY uses. It is also known as HLWEC in onetwo
    # For more info look for hlwec in the TORAY documentation
    cp = CodeParameters()
    cp["toray"] = ODS()
    cp["toray.bhalf"] = np.array(b_half)
    ods['ec_launchers.code.parameters'] = cp
    return ods

# GAS string -> mass number (A). A fired beam reports one of these;
# an unfired beam reports an empty string (after stripping).
NBI_GAS_A = {'H2': 1.0, 'D2': 2.0, 'HE': 4.0}


@machine_mapping_function(__regression_arguments__, pulse=180893)
def nbi_active_hardware(ods, pulse):
    beam_names = ["30L", "30R", "15L", "15R", "21L", "21R", "33L", "33R"]

    query = {}
    for beam_name in beam_names:
        for field in ["PINJ", "TINJ"]:
            query[f"{beam_name}.{field}"] = f"NB{beam_name}.{field}_{beam_name}"
            query[f"{beam_name}.{field}_time"] = f"dim_of(\\NB::TOP.NB{beam_name}.{field}_{beam_name}, 0)/1E3"
        for field in ["VBEAM"]:
            query[f"{beam_name}.{field}"] = f"NB{beam_name}.{field}"
            #query[f"{beam_name}.{field}_time"] = f"dim_of(\\NB::TOP.NB{beam_name}.{field}, 0)/1E3"
        for field in ["GAS"]:
            query[f"{beam_name}.{field}"] = f"NB{beam_name}.{field}"
    provider = ods.get_mds_provider('d3d')
    data = provider.raw('NB', pulse, query)

    beam_index = 0
    for beam_name in beam_names:
        if isinstance(data[f"{beam_name}.PINJ_time"], Exception):
            continue

        data[f"{beam_name}.VBEAM_time"] = data[f"{beam_name}.PINJ_time"]
        if isinstance(data[f"{beam_name}.VBEAM"], Exception):
            data[f"{beam_name}.VBEAM"] = data[f"{beam_name}.VBEAM_time"] * 0.0 + 80E3 # assume 80keV when beam voltage is missing

        nbu = ods["nbi.unit"][beam_index]
        nbu["name"] = beam_name
        nbu["power_launched.time"] = data[f"{beam_name}.PINJ_time"]
        nbu["power_launched.data"] = data[f"{beam_name}.PINJ"]
        nbu["energy.time"] = data[f"{beam_name}.VBEAM_time"]
        nbu["energy.data"] = data[f"{beam_name}.VBEAM"]
        beam_index += 1
        gas = data[f"{beam_name}.GAS"].strip()
        if not len(gas):
            nbu["species.a"] = 2.0
        else:
            assert gas in NBI_GAS_A, f"Unexpected NBI GAS value: {gas!r}"
            nbu["species.a"] = NBI_GAS_A[gas]
    return ods

# ================================
@machine_mapping_function(__regression_arguments__, pulse=133221)
def interferometer_hardware(ods, pulse):
    """
    Loads DIII-D CO2 interferometer chord locations

    The chord endpoints are approximative. They do not take into account
    the vessel wall contour of the shot. The values have been taken from OMFITprofiles.

    Data sources:
    DIII-D webpage: https://diii-d.gat.com/diii-d/Mci accessed 2018 June 07 by D. Eldon

    :param ods: an OMAS ODS instance

    :param pulse: int
    """

    # As of 2018 June 07, DIII-D has four interferometers
    # phi angles are compliant with odd COCOS
    ods['interferometer.channel.0.identifier'] = ods['interferometer.channel.0.name'] = 'r0'
    r0 = ods['interferometer.channel.0.line_of_sight']
    r0['first_point.phi'] = r0['second_point.phi'] = 225 * (-np.pi / 180.0)
    r0['first_point.r'], r0['second_point.r'] = 2.36, 1.01  # End points from OMFITprofiles
    r0['first_point.z'] = r0['second_point.z'] = 0.0
    Z_top = 1.24
    Z_bottom = -1.375
    for i, r in enumerate([1.48, 1.94, 2.10]):
        ods['interferometer.channel'][i + 1]['identifier'] = ods['interferometer.channel'][i + 1]['name'] = 'v{}'.format(i + 1)
        los = ods['interferometer.channel'][i + 1]['line_of_sight']
        los['first_point.phi'] = los['second_point.phi'] = 240 * (-np.pi / 180.0)
        los['first_point.r'] = los['second_point.r'] = r
        los['first_point.z'], los['second_point.z'] = Z_top, Z_bottom  # End points from OMFITprofiles

    for i in ods['interferometer.channel']:
        ch = ods['interferometer.channel'][i]
        ch['wavelength.0.value'] = 10.6e-6 #m
        for field in ch['line_of_sight.first_point'].keys():
            ch['line_of_sight.third_point'][field] = ch['line_of_sight.first_point'][field]
    return ods


def add_error_structure_channel(ods, ids_name, location, units):
    interferometer_struct = {ids_name: {}}
    channel_struct = {"coordinates": ("1- 1...N", "1- 1...N", location.split("error")[0] + "time")}
    channel_struct["documentation"] = """
Uncertainties broken down into individual contributions:
[0] -> stat. error
[1] -> sys. error
    """
    channel_struct["data_type"] =  "FLT_1D"
    channel_struct["units"] = units
    interferometer_struct[ids_name][location] = channel_struct
    add_extra_structures(interferometer_struct)

@machine_mapping_function(__regression_arguments__, pulse=133221)
def interferometer_data(ods, pulse):
    """
    Loads DIII-D CO2 interferometer measurement data

    :param pulse: int
    """
    from scipy.interpolate import interp1d

    ods1 = ODS()
    unwrap(interferometer_hardware)(ods1, pulse=pulse)

    if pulse <= 197528:
        BCI = "BCI::TOP"
    else:
        BCI = "BCI::TOP.MAIN"

    # fetch
    TDIs = {}
    for k in ods1['interferometer.channel']:
        identifier = ods1[f'interferometer.channel.{k}.identifier'].upper()
        TDIs[identifier] = f"\\{BCI}.DEN{identifier}"
        TDIs[f'{identifier}_validity'] = f"\\{BCI}.STAT{identifier}"
    TDIs['time'] = f"dim_of({TDIs['R0']})"
    TDIs['time_valid'] = f"dim_of({TDIs['R0_validity']})"
    provider = ods.get_mds_provider('d3d')
    data = provider.raw('BCI', pulse, TDIs)
    if isinstance(data['time'], Exception):
        printe('WARNING: CO2 interferometer data is missing')
        return
    # assign
    add_error_structure_channel(ods, "interferometer",  
                                f"interferometer.channel.:.n_e_line.error",
                                "m^-2")
    for k in ods1['interferometer.channel']:
        identifier = ods1[f'interferometer.channel.{k}.identifier'].upper()
        ods[f'interferometer.channel.{k}.n_e_line.time'] = data['time'] / 1.0e3
        ods[f'interferometer.channel.{k}.n_e_line.data'] = data[identifier] * 1e6
        valid = interp1d(
            data['time_valid'] / 1.0e3,
            -data[f'{identifier}_validity'],
            kind='nearest',
            bounds_error=False,
            fill_value='extrapolate',
            assume_sorted=True,
        )(ods[f'interferometer.channel.{k}.n_e_line.time'])
        ods[f'interferometer.channel.{k}.n_e_line.validity_timed'] = valid
        ne_err = [np.zeros_like(data[identifier]),
                  np.zeros_like(data[identifier])]
        ne_err[0][:] = np.std(data[identifier][data['time']<0]) * 1e6

        ne_err[1][:] = np.max(medfilt(np.abs(data[identifier][data['time'] < 0]), 5))* 1e6
        ne_err[0][valid<0] = np.inf
        ne_err[0][data[identifier]<0]  = np.inf
        ods[f'interferometer.channel.{k}.n_e_line.error'] = ne_err
        ods[f'interferometer.channel.{k}.n_e_line.data_error_upper'] = np.sum(ne_err, axis=0)

@machine_mapping_function(__regression_arguments__, pulse=200000)
def rip_hardware(ods, pulse):
    """
    Sets the DIII-D Radial Interferometer Polarimeter (RIP) chord locations
    and channel information.

    The chord endpoints are approximative. They do not take into account
    the vessel wall contour of the pulse.

    Data source: IDA-lite
    https://github.com/GA-IDA/ida_lite/blob/c1398c826b7a327d6629b5518c3219b8870436ce/D3D/synt_diags/RIP.py#L47

    :param ods: an OMAS ODS instance

    :param pulse: int
    """

    if pulse < 168823 :
        printe('WARNING: no RIP dignostic for this shot')
        return

    channels = ['Z','P', 'N'] 
    #T is availible since FY25 Fall run
    if pulse > 202680:
        channels.append('T')

    Rin  = 1.017
    Rout = 2.36
    z = 0, 0.135, -0.135 #m vertical position
    #T channel is at  283, but else it is the same as 0  
    if 'T' in channels:
        z = z + (0,)
    # phi angles are compliant with odd COCOS
    phi0 = 286.6 * (-np.pi / 180.0)
    conv0 = 6.71e15*2.0 #m^-2/rad *2 passes

    for i, ch in enumerate(channels):
        if pulse < 177052:
            #some channels are wierd for old shot... is it a phase difference??
            ods['polarimeter.channel'][i]['identifier'] = ods['polarimeter.channel'][i]['name'] = f'rpich{2*i+1}phi'.upper()
            ods['interferometer.channel'][i]['identifier'] = ods['interferometer.channel'][i]['name'] = f'rpich{2*i+2}phi'.upper()
            #availible also slow data at 10kHz
            if pulse > 169007:
                ods['polarimeter.channel'][i]['identifier'] += 'S'
                ods['interferometer.channel'][i]['identifier'] += 'S'
        else:
            ods['polarimeter.channel'][i]['identifier'] = ods['polarimeter.channel'][i]['name'] = f'rip{ch}'.upper()
            ods['interferometer.channel'][i]['identifier'] = ods['interferometer.channel'][i]['name'] = f'rip{ch}'.upper()

        if ch == 'T':
            phi = 283 * (-np.pi / 180.0)
            conv = 1.436*2.0
        else: 
            phi = phi0
            conv = conv0
        for system in ["interferometer", "polarimeter"]:
            los = ods[f'{system}.channel'][i]['line_of_sight']
            los['first_point.phi'] = los['second_point.phi'] = los['third_point.phi'] = phi
            los['first_point.r'], los['second_point.r'], los['third_point.r'] = Rout, Rin, Rout # End points from IDA-lite
            los['first_point.z'] = los['second_point.z'] = los['third_point.z'] = z[i]
        ods[f'polarimeter.channel'][i]['wavelength'] = 461.5e-6 #m
        ods['interferometer.channel'][i]['wavelength.0.value'] = 461.5e-6 #m
        ods['interferometer.channel'][i]['wavelength.0.phase_to_n_e_line'] = conv

@machine_mapping_function(__regression_arguments__, pulse=200000)
def rip_data(ods, pulse):
    """
    Loads DIII-D Radial Interferometer Polarimeter (RIP) measurement data

    :param ods: an OMAS ODS instance

    :param pulse: int
    """

    if pulse < 168823 :
        printe('WARNING: no RIP data for this shot')
        return
    
    ods1 = ODS()
    unwrap(rip_hardware)(ods1, pulse=pulse)

    tree = 'RPI'
    TDIs = {}

    # Each channel has 6 measurements: a1, a2, a3, b1, b2, and b3. Interferometric measurements are a1, a3, b1, and b3. Polarimetric measurements are a2 and b2. Noise in each measurement may differ, allowing one to perform cross-correlation to suppress noise.
    interferometer_measurements = ['a1', 'a3', 'b1', 'b3']
    n_int = len(interferometer_measurements)
    polarimeter_measurements = ['a2', 'b2']
    n_pol = len(polarimeter_measurements)

    for ch in ods1['interferometer.channel']:
        identifier = ods1['interferometer.channel'][ch]['identifier']
        if pulse < 177052:
            TDIs[identifier] = f"\\{tree}::{identifier}"
        else:
            for m in interferometer_measurements:
                TDIs[f'{identifier}{m}'] = f"\\{tree}::{identifier}{m}phis".upper()
            
    for ch in ods1['polarimeter.channel']:
        identifier = ods1['polarimeter.channel'][ch]['identifier']
        if pulse < 177052:
            TDIs[identifier] = f"\\{tree}::{identifier}"
        else:
            for m in polarimeter_measurements:
                TDIs[f'{identifier}{m}'] = f"\\{tree}::{identifier}{m}phis".upper()

    TDIs['time'] = f'dim_of({next(iter(TDIs.values()))})'

    provider = ods.get_mds_provider('d3d')
    data = provider.raw(tree, pulse, TDIs)
    if isinstance(data['time'], Exception):
        printe('WARNING: RIP data is missing')
        return

    time = data['time'] / 1e3 #s
    n_time = len(time)
    ioff = time.searchsorted(0)

    # downsample to 1kHz
    #freq_down = 1000 #Hz
    #nt = len(time)
    #n_down = int(round((nt-1)/(time[-1]-time[0]) / freq_down)) // 2 * 2 + 1

    for s in data:
        offset = data[s][1:ioff].mean()
        data[s] -= offset

        # use median to keep the fringe jumps sharp
        #data[s] = np.median(data[s][:nt//n_down*n_down].reshape(-1, n_down), 1)
    #time = time[:nt//n_down*n_down].reshape(-1, n_down).mean(1)
    if pulse >= 177052 :
        add_error_structure_channel(ods, "interferometer",  
                                    "interferometer.channel.:.n_e_line.error",
                                    "m^-2")
    for ch in ods1['interferometer.channel']:
        iden = ods1['interferometer.channel'][ch]['identifier']
        ods['interferometer.channel'][ch]['wavelength.0.phase_corrected.time'] = time
        ods['interferometer.channel'][ch]['n_e_line.time'] = time
        if pulse < 177052:
            phase = data[iden] * np.sign(data[iden].mean()) # ensure positivity
        else:
            phases = np.zeros([n_int, n_time])
            for i, m in enumerate(interferometer_measurements):
                phases[i] = data[f'{iden}{m}'] * np.sign(data[f'{iden}{m}'].mean()) # ensure positivity
                
            # make fringe jumps corrections
            # note: these corrections have only been tested on downsampled data (should be checked again)
            phases = np.rad2deg(np.unwrap(np.deg2rad(phases))) # unwrapped phase
            jumps = phases - np.median(phases, 1)[:, None]
            jumps = jumps - np.rad2deg(np.unwrap(np.deg2rad(jumps)))
            phases -= jumps
            ods['interferometer.channel'][ch]['wavelength.0.fringe_jump_correction_times'] = time
            ods['interferometer.channel'][ch]['wavelength.0.fringe_jump_correction'] = np.median(jumps, 0)

            phase = np.median(phases, 0)
            phase_err = phases.std(0) + phases[:,1:ioff].std(1).mean()
            ods['interferometer.channel'][ch]['wavelength.0.phase_corrected.data_error_upper'] = phase_err
            ne_line_err = phase_err * ods1['interferometer.channel'][ch]['wavelength.0.phase_to_n_e_line']
            ne_line_sys_error = np.zeros_like(ne_line_err)
            ne_line_sys_error[:] = np.max(medfilt(np.abs(phase[time < 0]), 5))* ods1['interferometer.channel'][ch]['wavelength.0.phase_to_n_e_line']

        ods['interferometer.channel'][ch]['wavelength.0.phase_corrected.data'] = phase
        # translates density phase to single-pass, line-integral density in m^-2.
        ne_line = phase * ods1['interferometer.channel'][ch]['wavelength.0.phase_to_n_e_line']
        ods['interferometer.channel'][ch]['n_e_line.data'] = ne_line

        valid = np.zeros(n_time, dtype=int)
        ods['interferometer.channel'][ch]['n_e_line.validity'] = 0
        if ne_line.mean() < 1e18:
            # issue with old discharges (175492), wrong calibration of the edge chords??
            ods['interferometer.channel'][ch]['n_e_line.validity'] = -1
            valid[:] = -1
        else:
            # enforce positivivity
            valid[ne_line < 0] = -1
        ods['interferometer.channel'][ch]['n_e_line.validity_timed'] = valid
        if pulse >= 177052:
            ne_line_err[ne_line < 0] = np.inf
            ods['interferometer.channel'][ch]['n_e_line.error'] = [ne_line_err, 
                                                                   ne_line_sys_error]
            ods[f'interferometer.channel.{ch}.n_e_line.data_error_upper'] = ne_line_err + ne_line_sys_error

    add_error_structure_channel(ods, "polarimeter",  
                                f"polarimeter.channel.:.faraday_angle.error",
                                "rad")
    for ch in ods1['polarimeter.channel']:
        iden = ods1['polarimeter.channel'][ch]['identifier']
        ods['polarimeter.channel'][ch]['faraday_angle.time'] = time
        ods['polarimeter.channel'][ch]['faraday_angle.validity'] = 0
        valid = np.zeros(n_time)
        if pulse < 177052:
            ods['polarimeter.channel'][ch]['faraday_angle.data'] = data[iden]
        else:
            angles = np.zeros([n_pol, n_time])
            for i, m in enumerate(polarimeter_measurements):
                angles[i] = data[f'{iden}{m}']
            #TODO do it better??
            ods['polarimeter.channel'][ch]['faraday_angle.data'] = angles.mean(0)
            angle_err = angles.std(0)# + angles[:, 1:ioff].std(1).mean()
            angle_err[angle_err <= 0] = np.inf
            median_angle = np.median(angles,0)
            angle_sys_error = np.zeros_like(angle_err)
            angle_sys_error[:] = np.max(medfilt(np.abs(median_angle[time < 0]), 5))
            ods['polarimeter.channel'][ch]['faraday_angle.error'] = [angle_err,
                                                                     angle_sys_error]
            ods[f'polarimeter.channel.{ch}.faraday_angle.data_error_upper'] = angle_err + angle_sys_error
            valid[angle_err <= 0] = -1
        ods['polarimeter.channel'][ch]['faraday_angle.validity_timed'] = valid


@machine_mapping_function(__regression_arguments__, pulse=200000)
def interferometer_polarimeter_hardware(ods, pulse, include_CO2=True, include_RIP=True):
    """
    Combines the interferometer and polarimeter hardware for CO2 and RIP diagnostics

    :param ods: an OMAS ODS instance

    :param pulse: int

    :param include_CO2: boolean

    :param include_RIP: boolean
    """

    n_CO2 = 0
    if include_CO2:
        ods1 = ODS()
        unwrap(interferometer_hardware)(ods1, pulse=pulse)
        n_CO2 = len(ods1['interferometer.channel'])
        for i in ods1['interferometer.channel']:
            ods['interferometer.channel'][i]['identifier'] = ods1['interferometer.channel'][i]['identifier']
            ods['interferometer.channel'][i]['name'] = ods1['interferometer.channel'][i]['name']
            ods['interferometer.channel'][i]['line_of_sight'] = ods1['interferometer.channel'][i]['line_of_sight']
            ods['interferometer.channel'][i]['wavelength.0.value'] = ods1['interferometer.channel'][i]['wavelength.0.value']

    if include_RIP:
        ods1 = ODS()
        unwrap(rip_hardware)(ods1, pulse=pulse)
        for i in ods1['interferometer.channel']:
            ods['interferometer.channel'][n_CO2 + i]['identifier'] = ods1['interferometer.channel'][i]['identifier']
            ods['interferometer.channel'][n_CO2 + i]['name'] = ods1['interferometer.channel'][i]['name']
            ods['interferometer.channel'][n_CO2 + i]['line_of_sight'] = ods1['interferometer.channel'][i]['line_of_sight']
            ods['interferometer.channel'][n_CO2 + i]['wavelength.0.value'] = ods1['interferometer.channel'][i]['wavelength.0.value']
            ods['interferometer.channel'][n_CO2 + i]['wavelength.0.phase_to_n_e_line'] = ods1['interferometer.channel'][i]['wavelength.0.phase_to_n_e_line']
        for i in ods1['polarimeter.channel']:
            ods['polarimeter.channel'][i]['identifier'] = ods1['polarimeter.channel'][i]['identifier']
            ods['polarimeter.channel'][i]['name'] = ods1['polarimeter.channel'][i]['name']
            ods['polarimeter.channel'][i]['line_of_sight'] = ods1['polarimeter.channel'][i]['line_of_sight']
            ods['polarimeter.channel'][i]['wavelength'] = ods1['polarimeter.channel'][i]['wavelength']

@machine_mapping_function(__regression_arguments__, pulse=200000)
def interferometer_polarimeter_data(ods, pulse, include_CO2=True, include_RIP=True):
    """
    Loads DIII-D interferometer and polarimter measurement data for CO2 and RIP

    :param ods: an OMAS ODS instance

    :param pulse: int

    :param include_CO2: boolean

    :param include_RIP: boolean
    """

    n_CO2 = 0
    if include_CO2:
        ods1 = ODS()
        unwrap(interferometer_data)(ods1, pulse=pulse)
        n_CO2 = len(ods1['interferometer.channel'])
        for i in ods1['interferometer.channel']:
            ods['interferometer.channel'][i]['n_e_line'] = ods1['interferometer.channel'][i]['n_e_line']

    if include_RIP:
        ods1 = ODS()
        unwrap(rip_data)(ods1, pulse=pulse)
        for i in ods1['interferometer.channel']:
            if 'phase_to_n_e_line' in ods['interferometer.channel'][n_CO2 + i]['wavelength.0']:
                conv = ods['interferometer.channel'][n_CO2 + i]['wavelength.0.phase_to_n_e_line']
            else:
                conv = None
            ods['interferometer.channel'][n_CO2 + i]['wavelength.0'] = ods1['interferometer.channel'][i]['wavelength.0']
            ods['interferometer.channel'][n_CO2 + i]['n_e_line'] = ods1['interferometer.channel'][i]['n_e_line']
            if not conv is None:
                ods['interferometer.channel'][n_CO2 + i]['wavelength.0.phase_to_n_e_line'] = conv
            

        for i in ods1['polarimeter.channel']:
            ods['polarimeter.channel'][i]['faraday_angle'] = ods1['polarimeter.channel'][i]['faraday_angle']


# ================================
@machine_mapping_function(__regression_arguments__, pulse=133221)
def thomson_scattering_hardware(ods, pulse, revision='BLESSED'):
    """
    Gathers DIII-D Thomson measurement locations

    :param pulse: int

    :param revision: string
        Thomson scattering data revision, like 'BLESSED', 'REVISIONS.REVISION00', etc.
    """
    unwrap(thomson_scattering_data)(ods, pulse, revision, _get_measurements=False)
    return ods


@machine_mapping_function(__regression_arguments__, pulse=133221)
def thomson_scattering_data(ods, pulse, revision='BLESSED', _get_measurements=True):
    """
    Loads DIII-D Thomson measurement data

    :param pulse: int

    :param revision: string
        Thomson scattering data revision, like 'BLESSED', 'REVISIONS.REVISION00', etc.
    """
    systems = ['TANGENTIAL', 'DIVERTOR', 'CORE']

    # get the actual data
    query = {'calib_nums': f'.ts.{revision}.header.calib_nums'}
    for system in systems:
        for quantity in ['R', 'Z', 'PHI']:
            query[f'{system}_{quantity}'] = f'.TS.{revision}.{system}:{quantity}'
        if _get_measurements:
            for quantity in ['TEMP', 'TEMP_E', 'DENSITY', 'DENSITY_E', 'TIME']:
                query[f'{system}_{quantity}'] = f'.TS.{revision}.{system}:{quantity}'
    provider = ods.get_mds_provider('d3d')
    tsdat = provider.raw('ELECTRONS', pulse, query)

    # Read the Thomson scattering hardware map to figure out which lens each chord looks through
    cal_set = tsdat['calib_nums'][0]
    query = {}
    for system in systems:
        query[f'{system}_hwmapints'] = f'.{system}.hwmapints'
    hw_ints = provider.raw('TSCAL', cal_set, query)

    # assign data in ODS
    i = 0
    for system in systems:
        if isinstance(tsdat[f'{system}_R'], Exception):
            continue
        nc = len(tsdat[f'{system}_R'])
        if not nc:
            continue

        # determine which lenses were used
        ints = hw_ints[f'{system}_hwmapints']
        if len(np.shape(ints)) < 2:
            # Contingency needed for cases where all view-chords are taken off of divertor laser and reassigned to core
            ints = ints.reshape(1, -1)
        lenses = ints[:, 2]

        # Assign data to ODS
        for j in range(nc):
            ch = ods['thomson_scattering']['channel'][i]
            ch['name'] = 'TS_{system}_r{lens:+0d}_{ch:}'.format(
                system=system.lower(), ch=j, lens=lenses[min(j,len(lenses)-1)]
            )
            ch['identifier'] = f'{system[0]}{j:02d}'
            ch['position']['r'] = tsdat[f'{system}_R'][j]
            ch['position']['z'] = tsdat[f'{system}_Z'][j]
            ch['position']['phi'] = -tsdat[f'{system}_PHI'][j] * np.pi / 180.0
            if _get_measurements:
                ch['n_e.time'] = tsdat[f'{system}_TIME'] / 1e3
                ne_error = tsdat[f'{system}_DENSITY_E'][j]
                ne_error[tsdat[f'{system}_DENSITY'][j] <=0] = np.inf
                ch['n_e.data'] = unumpy.uarray(tsdat[f'{system}_DENSITY'][j], ne_error)
                ch['t_e.time'] = tsdat[f'{system}_TIME'] / 1e3
                te_error = tsdat[f'{system}_TEMP_E'][j]
                te_error[tsdat[f'{system}_TEMP'][j] <=0] = np.inf
                ch['t_e.data'] = unumpy.uarray(tsdat[f'{system}_TEMP'][j], te_error)
            i += 1
    return ods


# ================================
@machine_mapping_function(__regression_arguments__, pulse=170325)
def electron_cyclotron_emission_hardware(ods, pulse, fast_ece=False):
    """
    Gathers DIII-D Electron cyclotron emission locations

    :param pulse: int

    :param fast_ece: bool
        Use data sampled at high frequency
    """
    unwrap(electron_cyclotron_emission_data)(ods, pulse, fast_ece=fast_ece, _measurements=False)
    return ods


@machine_mapping_function(__regression_arguments__, pulse=170325)
def electron_cyclotron_emission_data(ods, pulse=170325, fast_ece=False, _measurements=True):
    """
    Loads DIII-D Electron cyclotron emission data

    :param pulse: int

    :param fast_ece: bool
            Use data sampled at high frequency
    """
    fast_ece = 'F' if fast_ece else ''
    setup = '\\ECE::TOP.SETUP.'
    cal = '\\ECE::TOP.CAL%s.' % fast_ece
    TECE = '\\ECE::TOP.TECE' + fast_ece + '.TECE' + fast_ece

    query = {}
    for node, quantities in zip([setup, cal], [['ECEPHI', 'ECETHETA', 'ECEZH', 'FREQ', "FLTRWID"], ['NUMCH' + fast_ece]]):
        for quantity in quantities:
            query[quantity] = node + quantity
    query['TIME'] = f"dim_of({TECE + '01'})"
    provider = ods.get_mds_provider('d3d')
    ece_map = provider.raw('ELECTRONS', pulse, query)
    N_time = len(ece_map['TIME'])
    N_ch = ece_map['NUMCH' + fast_ece].item()

    if _measurements:
        query = {}
        for ich in range(1, N_ch + 1):
            query[f'T{ich}'] = TECE + '{0:02d}'.format(ich)
        ece_data = provider.raw('ELECTRONS', pulse, query)
        ece_uncertainty = {}
        for key in ece_data:
            # Calculate uncertainties and convert to eV
            # Assumes 7% calibration error (optimisitic) + Poisson uncertainty
            ece_uncertainty[key] = np.sqrt(np.abs(ece_data[key] * 1.e3)) + 70 * np.abs(ece_data[key])

    ods['ece.ids_properties.homogeneous_time'] = 1
    ods['ece.time'] = ece_map['TIME'] * 1.0e-3
    # Not in MDSplus
    if not _measurements:
        points = [{}, {}]
        points[0]['r'] = 2.5
        points[1]['r'] = 0.8
        points[0]['phi'] = np.deg2rad(ece_map['ECEPHI'])
        points[1]['phi'] = np.deg2rad(ece_map['ECEPHI'])
        dz = np.sin(np.deg2rad(ece_map['ECETHETA']))
        points[0]['z'] = ece_map['ECEZH']
        points[1]['z'] = points[0]['z'] + dz
        for entry, point in zip([ods['ece.line_of_sight.first_point'], ods['ece.line_of_sight.second_point']], points):
            for key in point:
                entry[key] = point[key]

    # Assign data to ODS
    f = np.zeros(N_time)
    for ich in range(N_ch):
        ch = ods['ece']['channel'][ich]
        if _measurements:
            ch['t_e']['data'] = unumpy.uarray(ece_data[f'T{ich + 1}'] * 1.0e3,
                                              ece_uncertainty[f'T{ich + 1}'] )# Already converted
        else:
            ch['name'] = 'ECE' + str(ich + 1)
            ch['identifier'] = TECE + '{0:02d}'.format(ich + 1)
            ch['time'] = ece_map['TIME'] * 1.0e-3
            f[:] = ece_map['FREQ'][ich]
            ch['frequency']['data'] = f * 1.0e9
            ch['if_bandwidth'] = ece_map['FLTRWID'][ich] * 1.0e9
    return ods


# ================================
@machine_mapping_function(__regression_arguments__, pulse=133221)
def bolometer_hardware(ods, pulse):
    """
    Load DIII-D bolometer chord locations

    Data sources:
    - iris:/fusion/usc/src/idl/efitview/diagnoses/DIII-D/bolometerpaths.pro
    - OMFIT-source/modules/_PCS_prad_control/SETTINGS/PHYSICS/reference/DIII-D/bolometer_geo , access 2018 June 11 by D. Eldon
    """
    printd('Setting up DIII-D bolometer locations...', topic='machine')

    # fmt: off
    if pulse < 91000:
        xangle = (
                np.array(
                    [292.4, 288.35, 284.3, 280.25, 276.2, 272.15, 268.1, 264.87, 262.27, 259.67, 257.07, 254.47, 251.87, 249.27, 246.67, 243.81,
                     235.81, 227.81, 219.81, 211.81, 203.81, 195.81, 187.81, 179.8, 211.91, 206.41, 200.91, 195.41, 189.91, 184.41, 178.91,
                     173.41, 167.91, 162.41, 156.91, 156.3, 149.58, 142.86, 136.14, 129.77, 126.77, 123.77, 120.77, 117.77, 114.77, 111.77,
                     108.77, 102.25]
                )
                * np.pi
                / 180.0
        )  # Converted to rad

        xangle_width = None

        zxray = (
                np.array(
                    [124.968, 124.968, 124.968, 124.968, 124.968, 124.968, 124.968, 124.968, 124.968, 124.968, 124.968, 124.968, 124.968,
                     124.968, 124.968, 129.87, 129.87, 129.87, 129.87, 129.87, 129.87, 129.87, 129.87, 129.87, -81.153, -81.153, -81.153,
                     -81.153, -81.153, -81.153, -81.153, -81.153, -81.153, -81.153, -81.153, -72.009, -72.009, -72.009, -72.009, -72.009,
                     -72.009, -72.009, -72.009, -72.009, -72.009, -72.009, -72.009, -72.009]
                )
                / 100.0
        )  # Converted to m

        rxray = (
                np.array(
                    [196.771, 196.771, 196.771, 196.771, 196.771, 196.771, 196.771, 196.771, 196.771, 196.771, 196.771, 196.771, 196.771,
                     196.771, 196.771, 190.071, 190.071, 190.071, 190.071, 190.071, 190.071, 190.071, 190.071, 190.071, 230.72, 230.72,
                     230.72, 230.72, 230.72, 230.72, 230.72, 230.72, 230.72, 230.72, 230.72, 232.9, 232.9, 232.9, 232.9, 232.9, 232.9,
                     232.9, 232.9, 232.9, 232.9, 232.9, 232.9, 232.9]
                )
                / 100.0
        )  # Converted to m

    else:
        # There is a bigger step before the very last channel. Found in two different sources.
        xangle = (
                np.array(
                    [269.4, 265.6, 261.9, 258.1, 254.4, 250.9, 247.9, 244.9, 241.9, 238.9, 235.9, 232.9, 228.0, 221.3, 214.5, 208.2, 201.1,
                     194.0, 187.7, 182.2, 176.7, 171.2, 165.7, 160.2, 213.7, 210.2, 206.7, 203.2, 199.7, 194.4, 187.4, 180.4, 173.4, 166.4,
                     159.4, 156.0, 149.2, 142.4, 135.8, 129.6, 126.6, 123.6, 120.6, 117.6, 114.6, 111.6, 108.6, 101.9]
                )
                * np.pi
                / 180.0
        )  # Converted to rad


        # Angular full width of the view-chord: calculations assume it's a symmetric cone.
        xangle_width = (
                np.array(
                    [3.082, 3.206, 3.317, 3.414, 3.495, 2.866, 2.901, 2.928, 2.947, 2.957, 2.96, 2.955, 6.497, 6.342, 6.103, 6.331, 6.697,
                     6.979, 5.51, 5.553, 5.546, 5.488, 5.38, 5.223, 3.281, 3.348, 3.402, 3.444, 3.473, 6.95, 6.911, 6.768, 6.526, 6.188,
                     5.757, 5.596, 5.978, 6.276, 6.49, 2.979, 2.993, 2.998, 2.995, 2.984, 2.965, 2.938, 2.902, 6.183]
                )
                * np.pi
                / 180.0
        )

        etendue = [ 3.0206e4, 2.9034e4, 2.8066e4, 2.7273e4, 2.6635e4, 4.0340e4, 3.9855e4, 3.9488e4, 3.9235e4, 3.9091e4, 3.9055e4, 3.9126e4, 0.7972e4,
                     0.8170e4, 0.8498e4, 0.7549e4, 0.7129e4, 0.6854e4, 1.1162e4, 1.1070e4, 1.1081e4, 1.1196e4, 1.1419e4, 1.1761e4, 2.9321e4, 2.8825e4,
                     2.8449e4, 2.8187e4, 2.8033e4, 0.7058e4, 0.7140e4, 0.7334e4, 0.7657e4, 0.8136e4, 0.8819e4, 0.7112e4, 0.6654e4, 0.6330e4, 0.6123e4,
                     2.9621e4, 2.9485e4, 2.9431e4, 2.9458e4, 2.9565e4, 2.9756e4, 3.0032e4, 3.0397e4, 0.6406e4, ]

        zxray = (
                np.array(
                    [72.817, 72.817, 72.817, 72.817, 72.817, 72.817, 72.817, 72.817, 72.817, 72.817, 72.817, 72.817, 72.817, 72.817, 72.817,
                     82.332, 82.332, 82.332, 82.332, 82.332, 82.332, 82.332, 82.332, 82.332, -77.254, -77.254, -77.254, -77.254, -77.254,
                     -77.254, -77.254, -77.254, -77.254, -77.254, -77.254, -66.881, -66.881, -66.881, -66.881, -66.881, -66.881, -66.881,
                     -66.881, -66.881, -66.881, -66.881, -66.881, -66.881]
                )
                / 100.0
        )  # Converted to m

        rxray = (
                np.array(
                    [234.881, 234.881, 234.881, 234.881, 234.881, 234.881, 234.881, 234.881, 234.881, 234.881, 234.881, 234.881, 234.881,
                     234.881, 234.881, 231.206, 231.206, 231.206, 231.206, 231.206, 231.206, 231.206, 231.206, 231.206, 231.894, 231.894,
                     231.894, 231.894, 231.894, 231.894, 231.894, 231.894, 231.894, 231.894, 231.894, 234.932, 234.932, 234.932, 234.932,
                     234.932, 234.932, 234.932, 234.932, 234.932, 234.932, 234.932, 234.932, 234.932]
                )
                / 100.0
        )  # Converted to m
    # fmt: on

    line_len = 3  # m  Make this long enough to go past the box for all chords.

    phi = np.array([60, 75])[(zxray > 0).astype(int)] * -np.pi / 180.0  # Convert to CCW radians
    fan = np.array(['Lower', 'Upper'])[(zxray > 0).astype(int)]
    fan_offset = np.array([0, int(len(rxray) // 2)])[(zxray < 0).astype(int)].astype(int)

    for i in range(len(zxray)):
        cnum = i + 1 - fan_offset[i]
        ods['bolometer']['channel'][i]['identifier'] = '{}{:02d}'.format(fan[i][0], cnum)
        ods['bolometer']['channel'][i]['name'] = '{} fan ch#{:02d}'.format(fan[i], cnum)
        cls = ods['bolometer']['channel'][i]['line_of_sight']  # Shortcut
        cls['first_point.r'] = rxray[i]
        cls['first_point.z'] = zxray[i]
        cls['first_point.phi'] = phi[i]
        cls['second_point.r'] = rxray[i] + line_len * np.cos(xangle[i])
        cls['second_point.z'] = zxray[i] + line_len * np.sin(xangle[i])
        cls['second_point.phi'] = cls['first_point.phi']
        ods['bolometer']['channel'][i]['etendue'] = etendue[i]

        '''The etendue is used as follows:
        The fundamental profile is radiated power in W/cm**3
        Along a sightline integral this would be int(Prad,dl) W/cm**2
        However the bolometer collects a wider angle and intgrates
        over a volume.  The GAprofiles tools use a monte-carlo response
        grid on 2D R,Z EFIT domain.  This can be approximated by
        the detector etendue.

        The etendue for each channel defined as 4*pi*L^2/Ad/Aa/cos
        where L is the distance from detector to aperture,
        Ad is detector area, Aa is aperture area and cos is the
        angle between the detector and aperture normal vectors.
        and has units of cm**-2.  Thus a line integrated radiated
        power int(Prad,dl) in cm**-2 needs to be divided by the
        etendue to compare to reported power in Watts.'''

    return ods


@machine_mapping_function(__regression_arguments__, pulse=149472)
def bolometer_data(ods, pulse):
    """
    Load DIII-D bolometer data

    """
    printd('Setting up DIII-D bolometer data...', topic='machine')

    ods1 = ODS()
    unwrap(bolometer_hardware)(ods1, pulse)

    # first get the list of signals that we want to fetch
    TDIs = {}
    for ch in ods1['bolometer.channel']:
        ch_name = ods1[f'bolometer.channel[{ch}].identifier']
        TDI = f'\\BOLOM::TOP.PRAD_01.POWER.BOL_{ch_name}_P'
        TDIs[f'{ch}_data'] = f"data({TDI})"
        TDIs[f'{ch}_time'] = f"dim_of({TDI},0)"

    # then fetch all the data for all signals
    provider = ods.get_mds_provider('d3d')
    all_data = provider.raw('BOLOM', pulse, TDIs)

    # assign the data to the ods
    for ch in ods1['bolometer.channel']:
        data = all_data[f'{ch}_data']
        try:
            error = data * 0.2
            error[error < 1e-5] = 1e-5
            time = all_data[f'{ch}_time']
            ods[f'bolometer.channel[{ch}].power.data'] = data
            ods[f'bolometer.channel[{ch}].power.data_error_upper'] = error
            ods[f'bolometer.channel[{ch}].power.time'] = time / 1e3
        except:
            printe(f'bolometer data was not found for channel {ch}')
    return ods


# ================================
@machine_mapping_function(__regression_arguments__, pulse=176235)
def langmuir_probes_hardware(ods, pulse):
    """
    Load DIII-D Langmuir probe locations without the probe's measurements

    :param ods: ODS instance

    :param pulse: int
        For a workable example, see 176235

    Data are written into ods instead of being returned.
    """

    unwrap(langmuir_probes_data)(ods, pulse, _get_measurements=False)
    return ods


@machine_mapping_function(__regression_arguments__, pulse=176235)
def langmuir_probes_data(ods, pulse, _get_measurements=True):
    """
    Gathers DIII-D Langmuir probe measurements and loads them into an ODS

    :param ods: ODS instance

    :param pulse: int
        For example, see 176235

    :param _get_measurements: bool
        Gather measurements from the probes, like saturation current, in addition to the hardware

    Data are written into ods instead of being returned.
    """
    import MDSplus

    tdi = r'GETNCI("\\langmuir::top.probe_*.r", "LENGTH")'
    # "LENGTH" is the size of the data, I think (in bits?). Single scalars seem to be length 12.
    printd(
        f'Setting up Langmuir probes {"data" if _get_measurements else "hardware description"}, '
        f'pulse {pulse}; checking availability, TDI={tdi}',
        topic='machine',
    )
    provider = ods.get_mds_provider('d3d')
    try:
        data_present = provider.data('LANGMUIR', pulse, tdi) > 0
    except MDSplus.MdsException:
        data_present = []
    nprobe = len(data_present)
    printd('Looks like up to {nprobe} Langmuir probes might have valid data for DIII-D#{pulse}', topic='machine')
    j = 0
    for i in range(nprobe):
        if data_present[i]:
            try:
                r = provider.data('langmuir', pulse, r'\langmuir::top.probe_{:03d}.r'.format(i))
                if r is None:
                    raise ValueError()
            except Exception:
                continue
            if r > 0:
                # Don't bother gathering more if r is junk
                z = provider.data('langmuir', pulse, r'\langmuir::top.probe_{:03d}.z'.format(i))
                pnum = provider.data('langmuir', pulse, r'\langmuir::top.probe_{:03d}.pnum'.format(i))
                label = provider.data('langmuir', pulse, r'\langmuir::top.probe_{:03d}.label'.format(i))
                printd('  Probe i={i:}, j={j:}, label={label:} passed the check; r={r:}, z={z:}'.format(**locals()), topic='machine')
                ods['langmuir_probes.embedded'][j]['position.r'] = r
                ods['langmuir_probes.embedded'][j]['position.z'] = z
                ods['langmuir_probes.embedded'][j]['position.phi'] = np.nan  # Didn't find this in MDSplus
                ods['langmuir_probes.embedded'][j]['identifier'] = 'PROBE_{:03d}: PNUM={}'.format(i, pnum)
                ods['langmuir_probes.embedded'][j]['name'] = str(label).strip()
                if _get_measurements:
                    t = provider.data('langmuir', pulse, rf'\langmuir::top.probe_{i:03d}.time')
                    ods['langmuir_probes.embedded'][j]['time'] = t

                    nodes = dict(
                        isat='ion_saturation_current',
                        dens='n_e',
                        area='surface_area_effective',
                        temp='t_e',
                        angle='b_field_angle',
                        pot='v_floating',
                        heatflux='heat_flux_parallel',
                    )
                    # Unit conversions: DIII-D MDS --> imas
                    unit_conversions = dict(
                        dens=1e6,  # cm^-3 --> m^-3   (MDSplus reports the units as 1e13 cm^-3, but this can't be)
                        isat=1,  # A --> A
                        temp=1,  # eV --> eV
                        area=1e-4,  # cm^2 --> m^2
                        pot=1,  # V --> V
                        angle=np.pi / 180,  # degrees --> radians
                        heatflux=1e3 * 1e4,  # kW cm^-2 --> W m^-2
                    )
                    for tdi_part, imas_part in nodes.items():
                        mds_dat_time = provider.dim_of('langmuir', pulse, rf'\langmuir::top.probe_{i:03d}.{tdi_part}', 0)
                        if np.array_equal(t, mds_dat_time):
                            mds_dat_data = provider.data('langmuir', pulse, rf'\langmuir::top.probe_{i:03d}.{tdi_part}')
                            ods['langmuir_probes.embedded'][j][f'{imas_part}.data'] = mds_dat_data * unit_conversions.get(tdi_part, 1)
                        else:
                            raise ValueError('Time base for Langmuir probe {i:03d} does not match {tdi_part} data')
                j += 1
    return ods

def add_n_i_charge_exchange():
    extra_structures = {}
    extra_structures["charge_exchange"] = {}
    # Need to use IMAS structure here
    sh = "charge_exchange.channel[:].ion[:].n_i"
    struct_stuct = {"data_type": "structure"}
    struct_stuct["documentation"] = "Ion density at channel measurement position"
    extra_structures["charge_exchange"][sh] = struct_stuct
    time_struct = {"coordinates": "1- 1...N"}
    time_struct["documentation"] = "Time [s]"
    time_struct["data_type"] =  "FLT_1D"
    time_struct["units"] = "[s]"
    extra_structures["charge_exchange"][f"{sh}.time"] = time_struct
    data_struct = {"coordinates": f"{sh}.time"}
    data_struct["documentation"] = "Ion density [1/m^3]"
    data_struct["data_type"] =  "FLT_1D"
    data_struct["units"] = "m^-3"
    extra_structures["charge_exchange"][f"{sh}.data"] = data_struct
    unc_struct = {"coordinates": f"{sh}.time"}
    unc_struct["documentation"] = "Ion density uncertainty [1/m^3]"
    unc_struct["data_type"] =  "FLT_1D"
    unc_struct["units"] = "m^-3"
    extra_structures["charge_exchange"][f"{sh}.data_error_upper"] = unc_struct
    add_extra_structures(extra_structures)


# Element symbol -> (nuclear charge, mass number) for every species CERFIT can fit.
# D is the only uncommon isotope in the list (different mass number than element atomic average for H) so a different letter is used
CER_ELEMENTS = {
    'D': (1, 2.0),
    'He': (2, 4.0),
    'Li': (3, 7.0),
    'B': (5, 11.0),
    'C': (6, 12.0),
    'N': (7, 14.0),
    'O': (8, 16.0),
    'F': (9, 19.0),
    'Ne': (10, 20.0),
    'Al': (13, 27.0),
    'Si': (14, 28.0),
    'Ar': (18, 40.0),
    'Ca': (20, 40.0),
    'Kr': (36, 84.0),
}

ROMAN_DIGITS = {'I': 1, 'V': 5, 'X': 10}

# '<element><charge state in Roman numerals><upper-lower transition>', e.g. 'C VI 8-7'.
# Spaces are optional and the transition levels may carry orbital letters ('C IV 6h-7i').
LINEID_PATTERN = re.compile('([A-Z][a-z]*) *([A-Z]*) *([0-9]*[a-z]*-[0-9]*[a-z]*)')


def roman_to_int(roman):
    total = 0
    highest = 0
    for char in reversed(roman):
        value = ROMAN_DIGITS[char]
        total += value if value >= highest else -value
        highest = max(highest, value)
    return total


def parse_cer_lineid(lineid, sub, channel):
    """Parse a CER CALIBRATION LINEID string into (label, a, z_ion, z_n).

    Charge exchange measures the ion in the charge state it held *before* capturing the
    beam electron, so the Roman numeral of the observed line is the ion charge: 'C VI 8-7'
    is emitted by C5+ but reports the C6+ population, giving z_ion = 6. z_n stays the
    nuclear charge of the element, so it is 6 for every carbon line including 'C IV'
    (z_ion = 4). Do not collapse the two.
    """
    if lineid is None or isinstance(lineid, Exception):
        raise ValueError(f'{sub} channel {channel:02d}: LINEID is missing')
    if isinstance(lineid, np.ndarray):
        lineid = lineid.item()
    if isinstance(lineid, bytes):
        lineid = lineid.decode()
    match = LINEID_PATTERN.search(lineid)
    element = match.group(1) if match else ''
    roman = match.group(2) if match else ''
    if element not in CER_ELEMENTS or not roman or not set(roman) <= set(ROMAN_DIGITS):
        raise ValueError(f'{sub} channel {channel:02d}: cannot parse LINEID {lineid!r}')
    z_n, a = CER_ELEMENTS[element]
    z_ion = roman_to_int(roman)
    symbol = 'H' if element == 'D' else element
    return str(f'{round(a)}{symbol}{z_ion}'), a, float(z_ion), float(z_n)


# ================================
@machine_mapping_function(__regression_arguments__, pulse=133221)
def charge_exchange_hardware(ods, pulse, analysis_type='CERQUICK'):
    """
    Gathers DIII-D CER measurement locations from MDSplus

    :param analysis_type: string
        CER analysis quality level like CERQUICK, CERAUTO, or CERFIT
    """
    unwrap(charge_exchange_data)(ods, pulse, analysis_type, _measurements=False)
    return ods


@machine_mapping_function(__regression_arguments__, pulse=168830)
def charge_exchange_data(ods, pulse, analysis_type='CERQUICK', _measurements=True):
    """
    Gathers DIII-D CER measurement data from MDSplus

    :param analysis_type: string
        CER analysis quality level like CERQUICK, CERAUTO, or CERFIT
    """

    printd('Setting up DIII-D CER data...', topic='machine')
    provider = ods.get_mds_provider('d3d')
    subsystems = ['TANGENTIAL', 'VERTICAL']

    # fetch
    TDIs = {}
    # look up reference
    look_up = {}
    # Number of channels in each system
    n_ch = {}
    active_channels = {}
    for sub in subsystems:
        active_channels[sub] = np.asarray(provider.raw('IONS', pulse, f'getnci("CER.{analysis_type}.{sub}.CHANNEL*:TIME","LENGTH")')) > 0
        n_ch[sub] = len(active_channels[sub]) 
        for channel in range(1, n_ch[sub]+1):
            if not active_channels[sub][channel - 1]:
                continue
            for pos in ['TIME', 'R', 'Z', 'VIEW_PHI']:
                TDIs[f'{sub}_{channel}_{pos}'] = f"CER.{analysis_type}.{sub}.CHANNEL{channel:02d}.{pos}"
            # Ion identity is calibration data, so it is fetched independently of _measurements
            TDIs[f'{sub}_{channel}_LINEID'] = f"CER.CALIBRATION.{sub}.CHANNEL{channel:02d}:LINEID"
            if _measurements:
                for pos in ['TEMP', 'TEMP_ERR', 'TEMP_ERR_PS', 'ROT', 'ROT_ERR', 'ROT_ERR_PS']:
                    if sub == 'TANGENTIAL' and pos == 'ROT':
                        pos1 = 'ROTC'
                    else:
                        pos1 = pos
                    TDIs[f'{sub}_{channel}_{pos}__data'] = f"CER.{analysis_type}.{sub}.CHANNEL{channel:02d}.{pos1}"
                    TDIs[f'{sub}_{channel}_{pos}__time'] = f"dim_of(CER.{analysis_type}.{sub}.CHANNEL{channel:02d}.{pos1}, 0)"
                for pos in ['FZ', 'ZEFF', 'NZ']:
                    look_up[f'{sub}_{channel}_{pos}__data'] = f"TCL('decomp IMPDENS.{analysis_type}.{pos}{sub[0]}{channel}', _output), _output"
                    
    references = provider.raw('IONS', pulse, look_up)
    impcon_TDIs = {}
    impcon_tree_name = None
    SIGNAL_PATTERN = re.compile(r'::TOP\.([A-Z0-9_.:]+?)[\s",].*?"([A-Z0-9_]+)"')
    for key, path in references.items():
        if "error" in path:
            continue
        match = SIGNAL_PATTERN.search(path)
        if not match:
            print(f"Failed to resolve {key}'s true location from {path}")
            continue
        new_path = match.group(1)  
        tree_name = match.group(2)
        if impcon_tree_name is None:
            impcon_tree_name = tree_name
        else:
            assert impcon_tree_name==tree_name, "References to multiple IMCPON trees in one IMPDENS analysis type are not supported."
        impcon_TDIs[key] = new_path
        impcon_TDIs[key.replace("_data", "_time")] = f"dim_of({new_path},0)"
    # fetch
    data = provider.raw('IONS', pulse, TDIs)
    if sys.version_info >= (3, 9):
        data = data | provider.raw(impcon_tree_name, pulse, impcon_TDIs)
    else:
        data = {**data, **provider.raw(impcon_tree_name, pulse, impcon_TDIs)}
    
    add_n_i_charge_exchange()

    for sub in subsystems:
        for channel in range(1, n_ch[sub]+1):
            if not active_channels[sub][channel - 1]:
                continue
            postime = data[f'{sub}_{channel}_TIME']
            if isinstance(postime, Exception):
                continue
            ch = ods['charge_exchange.channel.+'] # + does the next channel
            ch['name'] = 'impCER_{}{:02d}'.format(sub, channel)
            ch['identifier'] = '{}{:02d}'.format(sub[0], channel)
            label, a, z_ion, z_n = parse_cer_lineid(data[f'{sub}_{channel}_LINEID'], sub, channel)
            ch['ion.0.label'] = label
            ch['ion.0.a'] = a
            ch['ion.0.z_ion'] = z_ion
            ch['ion.0.z_n'] = z_n
            for pos in ['R', 'Z', 'VIEW_PHI']:
                posdat = data[f'{sub}_{channel}_{pos}']
                chpos = ch['position'][pos.lower().split('_')[-1]]
                chpos['time'] = postime / 1000.0
                chpos['data'] = posdat * -np.pi / 180.0 if pos == 'VIEW_PHI' and not isinstance(posdat, Exception) else posdat
            if _measurements:
                if not isinstance(data[f'{sub}_{channel}_TEMP__data'], Exception):
                    ch['ion.0.t_i.time'] = data[f'{sub}_{channel}_TEMP__time'] / 1000.e0
                    ch['ion.0.t_i.data'] = unumpy.uarray(data[f'{sub}_{channel}_TEMP__data'], 
                                                         data[f'{sub}_{channel}_TEMP_ERR_PS__data']
                                                         + data[f'{sub}_{channel}_TEMP_ERR__data'])
                if not isinstance(data[f'{sub}_{channel}_ROT__data'], Exception):
                    ch['ion.0.velocity_tor.time'] = data[f'{sub}_{channel}_ROT__time']/1000.0
                    ch['ion.0.velocity_tor.data'] = unumpy.uarray(data[f'{sub}_{channel}_ROT__data'] * 1000.0, 
                                                                  data[f'{sub}_{channel}_ROT_ERR_PS__data'] * 1000.0
                                                                  + data[f'{sub}_{channel}_ROT_ERR__data'] * 1000.0) # from Km/s to m/s
                if not isinstance(data[f'{sub}_{channel}_FZ__data'], Exception):
                    ch['ion.0.n_i_over_n_e.time'] = data[f'{sub}_{channel}_FZ__time']/1000.0
                    ch['ion.0.n_i_over_n_e.data'] = data[f'{sub}_{channel}_FZ__data'] * 0.01
                if not isinstance(data[f'{sub}_{channel}_NZ__data'], Exception):
                    ch['ion.0.n_i.time'] = data[f'{sub}_{channel}_FZ__time']/1000.0
                    ch['ion.0.n_i.data'] = data[f'{sub}_{channel}_NZ__data']
                if not isinstance(data[f'{sub}_{channel}_ZEFF__data'], Exception):
                    ch['zeff.time'] = data[f'{sub}_{channel}_ZEFF__time'] / 1000.0
                    ch['zeff.data'] = data[f'{sub}_{channel}_ZEFF__data']
    return ods

# ================================
@machine_mapping_function(__regression_arguments__, pulse=133221)
def magnetics_hardware(ods, pulse):
    r"""
    Load DIII-D tokamak flux loops and magnetic probes hardware geometry

    :param ods: ODS instance
    """
    # Handle cases where an MDSplus ID is passed instead of the pulse
    if len(str(pulse)) > 6:
        pulse = int(str(pulse)[:6])
    filename = support_filenames('d3d', 'mhdin_ods.json', pulse)
    tmp_ods = ODS()
    tmp_ods.load(filename)
    ods["magnetics"] = tmp_ods["magnetics"].copy()
    return ods

@machine_mapping_function(__regression_arguments__, pulse=147131)
def magnetics_floops_data(ods, pulse, store_differential=False, nref=0):
    ods1 = ODS()
    unwrap(magnetics_hardware)(ods1, pulse)
    unwrap(ip_bt_dflux_data)(ods1, pulse)

    with omas_environment(ods, cocosio=7):
        fetch_assign(
            ods,
            ods1,
            pulse,
            channels='magnetics.flux_loop',
            identifier='magnetics.flux_loop.{channel}.identifier',
            time='magnetics.flux_loop.{channel}.flux.time',
            data='magnetics.flux_loop.{channel}.flux.data',
            validity='magnetics.flux_loop.{channel}.flux.validity',
            mds_server='d3d',
            mds_tree='D3D',
            tdi_expression='ptdata2("{signal}",{pulse})',
            time_norm=0.001,
            data_norm=1.0,
        )

    # Apply compensations
    for compfile in ['btcomp', 'ccomp', 'icomp']:
        comp = get_support_file(D3DCompfile, support_filenames('d3d', compfile, pulse))
        if len(comp) == 0:
            raise ValueError(f"Could not find d3d {compfile} file")
        compshot = -1
        for shot in comp:
            if pulse > shot:
                compshot = shot
                break
        for compsig_name in comp[compshot]:
            if compsig_name == 'N1COIL' and pulse > 112962:
                continue
            provider = ods.get_mds_provider('d3d')
            compsig_data = provider.data(None, pulse, f'ptdata("{compsig_name}",{pulse})')
            compsig_time = provider.dim_of(None, pulse, f'ptdata("{compsig_name}",{pulse})', 0) / 1000.0
            for channel in ods['magnetics.flux_loop']:
                if f'magnetics.flux_loop.{channel}.identifier' in ods1 and ods[f'magnetics.flux_loop.{channel}.flux.validity'] >= 0:
                    sig = ods1[f'magnetics.flux_loop.{channel}.identifier']
                    if sig in comp[compshot][compsig_name]:
                        sigraw_time = ods[f'magnetics.flux_loop.{channel}.flux.time']
                        compsig_data_interp = np.interp(sigraw_time, compsig_time, compsig_data)
                        ods[f'magnetics.flux_loop.{channel}.flux.data'] -= comp[compshot][compsig_name][sig] * compsig_data_interp
                    else:
                            printe(f"No {compsig_name} compensation for {sig}, skipping")

    # Fetch uncertainties
    TDIs = {}
    for k in ods1['magnetics.flux_loop']:
        identifier = ods1[f'magnetics.flux_loop.{k}.identifier'].upper()
        TDIs[identifier] = f'pthead2("{identifier}",{pulse}), __rarray'

    provider = ods.get_mds_provider('d3d')
    data = provider.raw(None, pulse, TDIs)
    weights = D3Dmagnetics_weights(pulse, 'fwtsi')
    Ip = np.interp(ods[f'magnetics.flux_loop.0.flux.time'], ods1[f'magnetics.ip.0.time'], ods1[f'magnetics.ip.0.data']) # assuming all probes have the same time basis (expected, more efficient)
    for k in ods1['magnetics.flux_loop']:
        nt = len(ods[f'magnetics.flux_loop.{k}.flux.data'])
        if ods[f'magnetics.flux_loop.{k}.flux.validity'] == -2:
            # Set large uncertainty for invalid data
            ods[f'magnetics.flux_loop.{k}.flux.data_error_upper'] = np.inf * np.ones(nt)
        elif weights[k] < 0.5:
            # Use static weight to mark sensor invalid and set large uncertainty
            ods[f'magnetics.flux_loop.{k}.flux.validity'] = -2
            ods[f'magnetics.flux_loop.{k}.flux.data_error_upper'] = np.inf * np.ones(nt)
        else:
            # Convert digitizer counts (bit uncertainty) to flux; the header is per radian, flux.data in Wb
            identifier = ods1[f'magnetics.flux_loop.{k}.identifier'].upper()
            digi_error = 2 * np.pi * efit_digitizer_counts(pulse) * abs(data[identifier][3] * data[identifier][4]) * np.ones(nt)
            # Relative uncertainty from EFIT (probably an overestimate for error in compensations)
            rel_error = 0.03 * abs(ods[f'magnetics.flux_loop.{k}.flux.data'])
            # Approximate error in the flux loop positions estimated with DIII-D parameters (often largest error term)
            # Needs to use ods1 here since the position is not in ods. EFIT's term is per radian, flux.data in Wb.
            position_error = 2 * np.pi * 1.e-9 * ods1[f'magnetics.flux_loop.{k}.position.0.r'] * abs(Ip)
            # Use whichever error source is largest (this is how it is treated in EFIT)
            ods[f'magnetics.flux_loop.{k}.flux.data_error_upper'] = np.fmax.reduce([digi_error, rel_error, position_error])

    # Convert the differential fluxes to total
    # This is how DIII-D data has been stored since at least 1988, but IMAS does not support this type of flux loops
    ods[f'magnetics.flux_loop.{nref}.type.index'] = 1
    if not store_differential:
        # The uncertainty of the reference loop is not propagated into the other loops: adding the reference loop
        # is a normalization common to all loops, so its error is one offset shared by them, which a fit absorbs.
        # Each loop keeps the uncertainty of its own measurement.
        ref_data = ods[f'magnetics.flux_loop.{nref}.flux.data']
        len_ref = len(ref_data)
        for k in ods1['magnetics.flux_loop']:
            if k == nref or len(ods[f'magnetics.flux_loop.{k}.flux.data']) < 2:
                continue
            elif len(ods[f'magnetics.flux_loop.{k}.flux.data']) == len_ref:
                ods[f'magnetics.flux_loop.{k}.type.index'] = 1
                ods[f'magnetics.flux_loop.{k}.flux.data'] += ref_data
            else:
                ods[f'magnetics.flux_loop.{k}.type.index'] = 1
                ref_interp = interp1d(ods[f'magnetics.flux_loop.{nref}.flux.time'], ref_data, bounds_error=False, fill_value=(0, 0))(ods[f'magnetics.flux_loop.{k}.flux.time']) # would be faster outside of loop if this is common (not expected)

    return ods

@machine_mapping_function(__regression_arguments__, pulse=147131)
def magnetics_floops_voltage_data(ods, pulse):
    r"""
    Load DIII-D tokamak loop voltage measured on the flux loops

    Only one loop voltage signal is mapped per flux loop: the slow digitizer with the smallest dynamic range.
    Flux loops without a loop voltage signal get empty voltage arrays.

    Note: most users should just use the voltage from PSF1A (index 0). This is the standard for most
    DIII-D applications and the different positions for PSF6* complicates their interpretation. The
    magentics group also suggests using an LPF filter to make sure any time averages are causal.

    :param ods: ODS instance

    :param pulse: shot number
    """
    ods1 = ODS()
    unwrap(magnetics_hardware)(ods1, pulse)

    vloop_signals = {'PSF1A': 'VLOOP', 'PSF6NA': 'VLOOPF6NA', 'PSI11M': 'VLOOPI11M', 'PSI6A': 'VLOOPI6A'}

    TDIs = {}
    for identifier, signal in vloop_signals.items():
        TDIs[identifier + '.data'] = f'ptdata2("{signal}",{pulse})'
        TDIs[identifier + '.time'] = f'dim_of(ptdata2("{signal}",{pulse}),0)/1000.'
        TDIs[identifier + '.header'] = f'pthead2("{signal}",{pulse}), __rarray'
    provider = ods.get_mds_provider('d3d')
    data = provider.raw(None, pulse, TDIs)

    with omas_environment(ods, cocosio=7):
        for k in ods1['magnetics.flux_loop']:
            identifier = ods1[f'magnetics.flux_loop.{k}.identifier'].upper()
            if identifier not in vloop_signals:
                # Empty arrays keep the flux_loop array aligned with the hardware
                for quantity in ['data', 'time', 'data_error_upper']:
                    ods[f'magnetics.flux_loop.{k}.voltage.{quantity}'] = np.array([])
                continue
            nt = len(data[identifier + '.data'])
            ods[f'magnetics.flux_loop.{k}.voltage.data'] = data[identifier + '.data']
            ods[f'magnetics.flux_loop.{k}.voltage.time'] = data[identifier + '.time']
            # Convert digitizer counts (bit uncertainty) to voltage
            header = data[identifier + '.header']
            K = header[3] # inherent number
            rcg = header[4] # integrator calibration factor
            ods[f'magnetics.flux_loop.{k}.voltage.data_error_upper'] = abs(K * rcg) * np.ones(nt) * 6.02 # Est. 6 bit of noise variance using 200000 and Vloop


@machine_mapping_function(__regression_arguments__, pulse=147131)
def magnetics_probes_data(ods, pulse):
    ods1 = ODS()
    unwrap(magnetics_hardware)(ods1, pulse)

    with omas_environment(ods, cocosio=7):
        fetch_assign(
            ods,
            ods1,
            pulse,
            channels='magnetics.b_field_pol_probe',
            identifier='magnetics.b_field_pol_probe.{channel}.identifier',
            time='magnetics.b_field_pol_probe.{channel}.field.time',
            data='magnetics.b_field_pol_probe.{channel}.field.data',
            validity='magnetics.b_field_pol_probe.{channel}.field.validity',
            mds_server='d3d',
            mds_tree='D3D',
            tdi_expression='ptdata2("{signal}",{pulse})',
            time_norm=0.001,
            data_norm=1.0,
            homogeneous_time=False
        )

    # Apply compensations
    for compfile in ['btcomp', 'ccomp', 'icomp']:
        comp = get_support_file(D3DCompfile, support_filenames('d3d', compfile, pulse))
        if len(comp) == 0:
            raise ValueError(f"Could not find d3d {compfile} file")
        compshot = -1
        for shot in comp:
            if pulse > shot:
                compshot = shot
                break
        compsig_TDIs = {}
        if pulse > 112962 and 'N1COIL' in comp[compshot]:
            comp[compshot].pop('N1COIL')
        for compsig_name in comp[compshot]:
            compsig_TDIs[compsig_name] = f"ptdata2(\"{compsig_name}\",{pulse})"
            compsig_TDIs[compsig_name+"_time"] = f"dim_of(ptdata2(\"{compsig_name}\",{pulse}),0)"
        
        provider = ods.get_mds_provider('d3d')
        compsig_data = provider.raw(None, pulse, compsig_TDIs)

        for compsig_name in comp[compshot]:
            compsig = compsig_data[compsig_name]
            compsig_time = compsig_data[compsig_name+"_time"] * 1.e-3
            for channel in ods1['magnetics.b_field_pol_probe']:
                if (
                    f'magnetics.b_field_pol_probe.{channel}.identifier' in ods1
                    and ods[f'magnetics.b_field_pol_probe.{channel}.field.validity'] >= 0
                ):
                    sig = ods1[f'magnetics.b_field_pol_probe.{channel}.identifier']
                    if sig in comp[compshot][compsig_name]:
                        sigraw_time = ods[f'magnetics.b_field_pol_probe.{channel}.field.time']
                        compsig_data_interp = np.interp(sigraw_time, compsig_time, compsig)
                        ods[f'magnetics.b_field_pol_probe.{channel}.field.data'] -= comp[compshot][compsig_name][sig] * compsig_data_interp
                    else:
                        printe(f"No {compsig_name} compensation for {sig}, skipping")


    # Fetch uncertainties
    TDIs = {}
    for k in ods1['magnetics.b_field_pol_probe']:
        identifier = ods1[f'magnetics.b_field_pol_probe.{k}.identifier'].upper()
        TDIs[identifier] = f'pthead2("{identifier}",{pulse}), __rarray'

    provider = ods.get_mds_provider('d3d')
    data = provider.raw(None, pulse, TDIs)
    weights = D3Dmagnetics_weights(pulse, 'fwtmp2')

    for k in ods1['magnetics.b_field_pol_probe']:
        nt = len(ods[f'magnetics.b_field_pol_probe.{k}.field.data'])
        if ods[f'magnetics.b_field_pol_probe.{k}.field.validity'] == -2:
            # Set large uncertainty for invalid data
            ods[f'magnetics.b_field_pol_probe.{k}.field.data_error_upper'] = np.inf * np.ones(nt)
        elif weights[k] < 0.5:
            # Use static weight to mark sensor invalid and set large uncertainty
            ods[f'magnetics.b_field_pol_probe.{k}.field.validity'] = -2
            ods[f'magnetics.b_field_pol_probe.{k}.field.data_error_upper'] = np.inf * np.ones(nt)
        else:
            # Convert digitizer counts (bit uncertainty) to field
            identifier = ods1[f'magnetics.b_field_pol_probe.{k}.identifier'].upper()
            digi_error = abs(data[identifier][3] * data[identifier][4]) * np.ones(nt) * efit_digitizer_counts(pulse)
            # Relative uncertainty from EFIT (probably an overestimate for error in compensations)
            rel_error = 0.03 * abs(ods[f'magnetics.b_field_pol_probe.{k}.field.data'])
            # Use whichever error source is largest (this is how it is treated in EFIT)
            ods[f'magnetics.b_field_pol_probe.{k}.field.data_error_upper'] = np.fmax(digi_error, rel_error)


@machine_mapping_function(__regression_arguments__, pulse=133221)
def ip_bt_dflux_data(ods, pulse):
    r"""
    Load DIII-D tokamak Ip, Bt, and diamagnetic flux data

    :param ods: ODS instance

    :param pulse: shot number
    """

    mappings = {'magnetics.ip.0': 'IP', 'magnetics.ip.1': 'IPSPR15V', 'tf.b_field_tor_vacuum_r': 'BT', 'magnetics.diamagnetic_flux.0': 'DIAMAG3'}

    with omas_environment(ods, cocosio=7):
        TDIs = {}
        for key, val in mappings.items():
            TDIs[key + '.data'] = f'ptdata("{val}",{pulse})'
            TDIs[key + '.time'] = f'dim_of(ptdata2("{val}",{pulse}),0)'
            TDIs[key + '.data_error_upper'] = f'pthead2("{val}",{pulse}), __rarray'

        provider = ods.get_mds_provider('d3d')
        data = provider.raw(None, pulse, TDIs)
        for key in TDIs.keys():
            if 'data_error_upper' in key:
                nt = len(ods[key[:-12]])
                # EFIT's digitizer floor for IP. EFIT does not use IPSPR15V (processed real data, no digitizer count)
                # and does not weight Bt and the diamagnetic flux by vbit: they keep 10 counts
                n_counts = efit_digitizer_counts(pulse) if key.startswith('magnetics.ip.0.') else 10
                ods[key] = abs(data[key][3] * data[key][4]) * np.ones(nt) * n_counts
            elif 'time' in key:
                ods[key] = data[key] / 1000.0
            else:
                ods[key] = data[key]

            if 'magnetics.diamagnetic_flux.0.data' in key:
                ods[key] *= 1e-3

            if 'tf.b_field_tor_vacuum_r.data' in key:
                ods[key] *= 1.6955

            # IPSPR15V is in units of 2 V/MA, multiply by 500e3 to convert to Amperes
            if 'magnetics.ip.1.data' in key or 'magnetics.ip.1.data_error_upper' in key:
                ods[key] *= 500e3

        # Add method names for IP measurements
        ods['magnetics.ip.0.method_name'] = 'IP'
        ods['magnetics.ip.1.method_name'] = 'IPSPR15V'


# ================================
def add_extra_profile_structures():
    extra_structures = {}
    extra_structures["core_profiles"] = {}
    # Need to use IMAS structure here
    sh = "core_profiles.profiles_1d"
    for quant in ["ion[:].density_fit.psi_norm", "electrons.density_fit.psi_norm",
                  "ion[:].temperature_fit.psi_norm", "electrons.temperature_fit.psi_norm",
                  "ion[:].velocity.toroidal_fit.psi_norm"]:
        if "velocity" in quant:
            psi_struct = {"coordinates": "1- 1...N"}
        else:
            psi_struct = {"coordinates": sh + "[:]." + quant.replace("psi_norm", "rho_tor_norm")}
        psi_struct["documentation"] = "Normalized Psi for fit data."
        psi_struct["data_type"] =  "FLT_1D"
        psi_struct["units"] = ""
        extra_structures["core_profiles"][f"core_profiles.profiles_1d[:].{quant}"] = psi_struct
    velo_axis = {}
    velo_axis["documentation"] = "Information on the fit used to obtain the toroidal velocity profile [m/s]"
    velo_axis["data_type"] =  "FLT_1D"
    velo_axis["units"] = "m.s^-1"
    extra_structures["core_profiles"][f"core_profiles.profiles_1d[:].ion[:].velocity.toroidal_fit.rho_tor_norm"] = velo_axis
    velo_struct = {"coordinates": sh + "[:]." + "ion[:].velocity.toroidal_fit.rho_tor_norm"}
    velo_struct["documentation"] = "Information on the fit used to obtain the toroidal velocity profile [m/s]"
    velo_struct["data_type"] =  "FLT_1D"
    velo_struct["units"] = "m.s^-1"
    extra_structures["core_profiles"][f"core_profiles.profiles_1d[:].ion[:].velocity.toroidal_fit.psi_norm"] = velo_struct
    extra_structures["core_profiles"][f"core_profiles.profiles_1d[:].ion[:].velocity.toroidal_fit.measured"] = velo_struct
    extra_structures["core_profiles"][f"core_profiles.profiles_1d[:].ion[:].velocity.toroidal_fit.measured_error_upper"] = velo_struct
    # electrons.pressure and pressure_ion_total are standard IMAS nodes; these two are not
    pressure_struct = {"coordinates": sh + "[:].grid.rho_tor_norm"}
    pressure_struct["documentation"] = "Pressure profile added for DIII-D OMFIT_PROFS"
    pressure_struct["data_type"] = "FLT_1D"
    pressure_struct["units"] = "Pa"
    for quant in ["pressure_ion_non_thermal", "pressure_total"]:
        extra_structures["core_profiles"][f"core_profiles.profiles_1d[:].{quant}"] = pressure_struct
    add_extra_structures(extra_structures)


@machine_mapping_function(__regression_arguments__, pulse=194844, PROFILES_tree="OMFIT_PROFS", PROFILES_run_id='001',
                          core_profiles_strict_grid=True)
def core_profiles_profile_1d(ods, pulse, PROFILES_tree="OMFIT_PROFS", PROFILES_run_id=None, core_profiles_strict_grid=True):
    from scipy.interpolate import interp1d
    from scipy.interpolate import InterpolatedUnivariateSpline

    ods["core_profiles.ids_properties.homogeneous_time"] = 1
    sh = "core_profiles.profiles_1d"
    if "OMFIT_PROFS" in PROFILES_tree:
        add_extra_profile_structures()
        # May extend beyond rho = 1.0
        pulse_id = pulse
        if PROFILES_run_id is not None:
            pulse_id = int(str(pulse) + PROFILES_run_id)
        query = OrderedDict()
        
        # These quantities have an uncertainty associated with them
        query["electrons.density"] = "N_E"
        query["electrons.density_thermal"] = "N_E"
        query["electrons.density_fit.measured"] = "RW_N_E"
        query["electrons.temperature"] = "T_E"
        query["electrons.temperature_fit.measured"] = "RW_T_E"
        query["ion[0].density_thermal"] = "N_D"
        query["ion[0].temperature"] = "T_D"
        query["ion[1].velocity.toroidal"] = "V_TOR_C"
        query["ion[1].velocity.toroidal_fit.measured"] = "RW_V_TOR_C"
        query["ion[1].density_thermal"] = "N_C"
        query["ion[1].density_fit.measured"] = "RW_N_C"
        query["ion[1].temperature"] = "T_C"
        query["ion[1].temperature_fit.measured"] = "RW_T_C"
        query["zeff"] = "ZEFF"

        uncertain_entries = list(query.keys())
        query["electrons.density_fit.psi_norm"] = "PS_N_E"
        query["electrons.temperature_fit.psi_norm"] = "PS_T_E"
        query["ion[1].density_fit.psi_norm"] = "PS_N_C"
        query["ion[1].temperature_fit.psi_norm"] = "PS_T_C"
        query["ion[1].velocity.toroidal_fit.psi_norm"]= "PS_V_TOR_C"
        query["e_field.radial"] = "ER_C"
        query["grid.rho_tor_norm"] = "rho"
        query["electrons.pressure"] = "P_E"
        query["pressure_ion_non_thermal"] = "P_FAST_D"
        query["j_ohmic"] = "J_OHM"
        query["j_tor"] = "J_TOT"
        query["j_bootstrap"] = "J_BS"

        normal_entries = set(query.keys()) - set(uncertain_entries)
        # grid.psi (absolute poloidal flux) is fetched here but written manually below so
        # the COCOS transform is applied and psi_magnetic_axis/boundary can be derived.
        query["grid.psi"] = "PSI"
        # Raw ion pressures fetched here but written manually below: pressure_ion_total
        # and pressure_total are sums and pressure_total is a non-standard structure.
        query["_pressure_deuterium"] = "P_D"
        query["_pressure_carbon"] = "P_C"
        omfit_profiles_node = '\\TOP.'
        for entry in query:
            query[entry] = omfit_profiles_node + query[entry]
        for entry in uncertain_entries:
            query[entry + "_error_upper"] = "error_of(" + query[entry] + ")"
        # Get MDS provider from ODS instance (cached per server)
        provider = ods.get_mds_provider('d3d')
        data = provider.raw(PROFILES_tree, pulse_id, query)
        if data is None:
            print("No MDSplus data")
            raise ValueError(f"Could not find any data in MDSplus for {pulse} and {PROFILES_tree}")
        data['time'] = provider.dim_of(PROFILES_tree, pulse_id, "\\TOP.n_e", 1) * 1.e-3
        psi_n = provider.dim_of(PROFILES_tree, pulse_id, "\\TOP.n_e", 0)
        if core_profiles_strict_grid:
            mask = data["grid.rho_tor_norm"] <= 1.0
        else:
            mask = np.ones(data["grid.rho_tor_norm"].shape, dtype=bool)
        data['grid.rho_pol_norm'] = np.zeros((data['time'].shape + psi_n.shape))
        data['grid.rho_pol_norm'][:] = np.sqrt(psi_n)
        # for density_thermal in densities:
        #     data[density_thermal] *= 1.e6

        for unc in ["", "_error_upper"]:
            data[f"ion[0].velocity.toroidal{unc}"] = data[f"ion[1].velocity.toroidal{unc}"]
        ods["core_profiles.time"] = data['time']
        sh = "core_profiles.profiles_1d"
        rho_spl = []
        for i_time, time in enumerate(data["time"]):
            ods[f"{sh}[{i_time}].grid.rho_pol_norm"] = data['grid.rho_pol_norm'][i_time][mask[i_time]]
            # We will need this spline later to calculate the mandatory rho_tor_norm of the measurements
            rho_spl.append(InterpolatedUnivariateSpline(psi_n, data["grid.rho_tor_norm"][i_time]))
        
        # Do these first because we need to make sure that "ion[0]" is filled before we touch ion[1]
        for entry in uncertain_entries + ["ion[0].velocity.toroidal"]:
            if isinstance(data[entry], Exception):
                continue
            # Need to set _fit.rho_tor_norm first otherwise the IMAS consistency checker complains
                #
            for i_time, time in enumerate(data["time"]):
                ods[f'{sh}[{i_time}].time'] = data['time'][i_time]
                try:
                    if "_fit.measured" in entry:
                        data_mask = np.isfinite(data[entry][i_time])
                        # Set rho_tor before we set anything else
                        ods[f"{sh}[{i_time}]." + entry.replace("measured", "rho_tor_norm")] = rho_spl[i_time](data[entry.replace("measured", "psi_norm")][i_time][data_mask])
                        # Isfinite mask for measurements and fit
                        ods[f"{sh}[{i_time}]." + entry] = data[entry][i_time][data_mask]
                        ods[f"{sh}[{i_time}]." + entry + "_error_upper"] = data[entry + "_error_upper"][i_time][data_mask]
                    else:
                        ods[f"{sh}[{i_time}]." + entry] = data[entry][i_time][mask[i_time]]
                        ods[f"{sh}[{i_time}]." + entry + "_error_upper"] = data[entry + "_error_upper"][i_time][mask[i_time]]
                except Exception as e:
                    print("Uncertain entry", entry)
                    print("================ DATA =================")
                    print(data[entry][i_time])
                    print("================ ERROR =================")
                    print(data[entry + "_error_upper"][i_time])

                    print(data[entry][i_time].shape,
                          data[entry + "_error_upper"][i_time].shape)
                    print(e)
        for entry in normal_entries:
            if isinstance(data[entry], Exception):
                continue
            for i_time, time in enumerate(data["time"]):
                # Make sure all the grids are set before we set the actual entries
                try:
                    if "_fit.psi_norm" in entry:
                        data_mask = np.isfinite(data[entry.replace("psi_norm","measured")][i_time])
                        ods[f"{sh}[{i_time}]."+entry] = data[entry][i_time][data_mask]
                    else:
                        ods[f"{sh}[{i_time}]."+entry] = data[entry][i_time][mask[i_time]]
                except Exception as e:
                    print("Normal entry", entry)
                    print("================ DATA =================")
                    print(data[entry][i_time])
                    print(e)
        # Absolute poloidal flux (COCOS-sensitive) plus the axis/boundary values derived
        # from it. Identify the gEQDSK COCOS convention dynamically from BCENTR/CPASMA
        # (same as the equilibrium mapping's MDS_gEQDSK_psi — DIII-D is not always COCOS 7),
        # transform the full profile to COCOS 11 (IMAS), then derive psi_magnetic_axis
        # (psi_norm index 0) and psi_boundary (interpolated at psi_norm = 1.0)
        # from the transformed full profile.
        if not isinstance(data["grid.psi"], Exception):
            cocosio = MDS_gEQDSK_COCOS_identify(ods, 'd3d', pulse, 'EFIT01')
            psi_full = data["grid.psi"] * cocos_transform(cocosio, 11)["PSI"]
            for i_time, time in enumerate(data["time"]):
                ods[f"{sh}[{i_time}].grid.psi"] = psi_full[i_time][mask[i_time]]
                ods[f"{sh}[{i_time}].grid.psi_magnetic_axis"] = psi_full[i_time][0]
                ods[f"{sh}[{i_time}].grid.psi_boundary"] = float(
                    InterpolatedUnivariateSpline(psi_n, psi_full[i_time])(1.0)
                )
        # pressure_ion_total = P_D + P_C; pressure_total sums the IMAS pressure fields
        pressure_inputs = ["electrons.pressure", "pressure_ion_non_thermal",
                           "_pressure_deuterium", "_pressure_carbon"]
        if not any(isinstance(data[entry], Exception) for entry in pressure_inputs):
            p_ion_total = data["_pressure_deuterium"] + data["_pressure_carbon"]
            p_total = data["electrons.pressure"] + data["pressure_ion_non_thermal"] + p_ion_total
            for i_time, time in enumerate(data["time"]):
                ods[f"{sh}[{i_time}].pressure_ion_total"] = p_ion_total[i_time][mask[i_time]]
                ods[f"{sh}[{i_time}].pressure_total"] = p_total[i_time][mask[i_time]]
        for i_time, time in enumerate(data["time"]):
            ods[f"{sh}[{i_time}].ion[0].element[0].z_n"] = 1
            ods[f"{sh}[{i_time}].ion[0].element[0].a"] = 2.0141
            ods[f"{sh}[{i_time}].ion[1].element[0].z_n"] = 6
            ods[f"{sh}[{i_time}].ion[1].element[0].a"] = 12.011
            ods[f"{sh}[{i_time}].ion[0].label"] = "D"
            ods[f"{sh}[{i_time}].ion[1].label"] = "C"
    else:
        # ZIPFIT
        query = {
            "electrons.density_thermal": "\\TOP.PROFILES.EDENSFIT",
            "electrons.density": "\\TOP.PROFILES.EDENSFIT",
            "electrons.temperature": "\\TOP.PROFILES.ETEMPFIT",
            "ion[1].density_thermal": "\\TOP.PROFILES.ZDENSFIT",
            "ion[0].temperature": "\\TOP.PROFILES.ITEMPFIT",
            "ion[1].temperature": "\\TOP.PROFILES.ITEMPFIT",
            "ion[1].rotation_frequency_tor": "\\TOP.PROFILES.TROTFIT",
        }
        for entry in list(query.keys()):
            query["time__" + entry] = f"dim_of({query[entry]},1)"
            query["rho__" + entry] = f"dim_of({query[entry]},0)"

        provider = ods.get_mds_provider('d3d')
        data = provider.raw(PROFILES_tree, pulse, query)

        # processing
        for entry in data.keys():
            if isinstance(data[entry], Exception):
                continue
            elif "rho" in entry:
                pass
            elif "time" in entry:
                data[entry] *= 1E-3 # in [s]
            elif "density" in entry:
                data[entry] *= 1E19 # in [m^-3]
            elif "temperature" in entry:
                data[entry] *= 1E3 # in [eV]
            elif "rotation" in entry:
                data[entry] *= 1E3 # in [rad/s]

        time = provider.raw("EFIT01", pulse, "\\TOP.RESULTS.GEQDSK.GTIME/1000.")
        # every ZIPFIT profile has the same spatial grid so use whatever is first in query
        for entry in query.keys():
            if entry.startswith("rho__") and not isinstance(data[entry], Exception) and len(data[entry])>0:
                rho_tor_norm = data[entry]
                break
        if core_profiles_strict_grid:
            rho_tor_norm = rho_tor_norm[rho_tor_norm<=1.0]
        ods["core_profiles.time"] = time
        for i_time, time0 in enumerate(time):
            ods[f"{sh}[{i_time}].time"] = time0
            ods[f"{sh}[{i_time}].grid.rho_tor_norm"] = rho_tor_norm
            ods[f"{sh}[{i_time}].ion[0].element[0].z_n"] = 1
            ods[f"{sh}[{i_time}].ion[0].element[0].a"] = 2.0141
            ods[f"{sh}[{i_time}].ion[1].element[0].z_n"] = 6
            ods[f"{sh}[{i_time}].ion[1].element[0].a"] = 12.011
            ods[f"{sh}[{i_time}].ion[0].label"] = "D"
            ods[f"{sh}[{i_time}].ion[1].label"] = "C"
            for entry in data.keys():
                if "__" in entry or isinstance(data[entry], Exception):
                    continue
                if np.min(np.abs(data["time__" + entry] - time0)) < 1.e-3:
                    time_index = np.argmin(np.abs(data["time__" + entry] - time0))
                    rho = data["rho__" + entry]
                    if core_profiles_strict_grid:
                        mask = rho <= 1.0
                    else:
                        mask = np.ones(rho.shape, dtype=bool)
                    ods[f"{sh}[{i_time}]."+entry] = data[entry][time_index][mask]
            # deuterium from quasineutrality
            try:
                ods[f"{sh}[{i_time}].ion[0].density_thermal"] = ods[f"{sh}[{i_time}].electrons.density_thermal"] - ods[f"{sh}[{i_time}].ion[1].density_thermal"] * 6
            except Exception:
                pass

# ================================
@machine_mapping_function(__regression_arguments__, pulse=133221, PROFILES_tree="ZIPFIT01", PROFILES_run_id=None)
def core_profiles_global_quantities_data(ods, pulse, PROFILES_tree="ZIPFIT01", PROFILES_run_id=None):
    from scipy.interpolate import interp1d
    mpulse = pulse
    if len(str(pulse))>8:
        mpulse = int(str(pulse)[:6])

    with omas_environment(ods, cocosio=7):
        cp = ods['core_profiles']
        gq = ods['core_profiles.global_quantities']

        if 'time' not in cp:
            provider = ods.get_mds_provider('d3d')
            if "ZIPFIT0" in PROFILES_tree:
                cp['time'] = provider.dim_of(PROFILES_tree, pulse, "\\TOP.PROFILES.EDENSFIT", 1) * 1e-3
            elif "OMFIT_PROFS" in PROFILES_tree and PROFILES_run_id is not None:
                pulse_id = int(str(pulse) + PROFILES_run_id)
                cp['time'] = provider.dim_of(PROFILES_tree, pulse_id, "\\TOP.n_e", 1) * 1.e-3
            else:
                raise ValueError(f"Trying to access global_quantities with unknown profiles tree: {PROFILES_tree}")
        t = cp['time']

        provider = ods.get_mds_provider('d3d')
        vloop_time = provider.dim_of(None, pulse, f"ptdata2(\"VLOOP\",{pulse})", 0) * 1e-3
        vloop_data = provider.data(None, pulse, f"ptdata2(\"VLOOP\",{pulse})")
        gq['v_loop'] = interp1d(vloop_time, vloop_data, bounds_error=False, fill_value=np.nan)(t)
    return ods

# ================================
@machine_mapping_function(__regression_arguments__, pulse=133221)
def wall(ods, pulse, EFIT_tree="EFIT01", EFIT_run_id=None):
    run = pulse
    if EFIT_run_id is not None:
        run = int(str(pulse) + str(EFIT_run_id))
        if EFIT_tree != "EFIT":
            raise ValueError(f"Invalid EFIT tree for specifying EFIT_run_id: {EFIT_tree}")
    provider = ods.get_mds_provider('d3d')
    lim = provider.raw(EFIT_tree, run, "\\TOP.RESULTS.GEQDSK.LIM")
    ods["wall.description_2d.0.limiter.unit.0.outline.r"] = lim[:,0]
    ods["wall.description_2d.0.limiter.unit.0.outline.z"] = lim[:,1]
    ods["wall.description_2d.0.limiter.type.index"] = 0
    ods["wall.description_2d.0.limiter.type.name"] = EFIT_tree if EFIT_run_id is None else EFIT_run_id + EFIT_tree
    ods["wall.time"] = [0.0]
    ods["wall.ids_properties.homogeneous_time"] = 1

# ================================
@machine_mapping_function(__regression_arguments__, pulse=174436)
def reflectometer_hardware(ods, pulse):
    """
    Loads DIII-D reflectometer chord locations

    The chord endpoints are approximative. They do not take into account
    the vessel wall contour of the shot. The values have been taken from IDA-lite.

    Data sources: https://github.com/GA-IDA/ida_lite/blob/c1398c826b7a327d6629b5518c3219b8870436ce/D3D/synt_diags/REFL.py#L41

    :param ods: an OMAS ODS instance

    :param pulse: int
    """
    bands=['Q','V','QO', 'VO']

    # reflectometer LOS, not actual location of measured density!
    R_in, R_out = 1.6, 2.377
    Z0 =  0.0254

    # phi angles are compliant with odd COCOS
    for i, band in enumerate(bands):
        ods['reflectometer_profile.channel'][i]['identifier'] = ods['reflectometer_profile.channel'][i]['name'] = f'{band}BAND'
        if 'O' in band:
            ods['reflectometer_profile.channel'][i]['mode'] = 'O'
        else:
            ods['reflectometer_profile.channel'][i]['mode'] = 'X'
        los = ods['reflectometer_profile.channel'][i]['line_of_sight_emission']
        los['first_point.r'], los['second_point.r'] = R_out, R_in  # End points from IDA-lite
        # TODO: is this correct? publications suggest the antennas (emission and detection) are tilted...
        los['first_point.z'] = los['second_point.z'] = Z0
        los['first_point.phi'] = los['second_point.phi'] = 255 * (-np.pi / 180.0)


@machine_mapping_function(__regression_arguments__, pulse=174436)
def reflectometer_data(ods, pulse):
    """
    Loads DIII-D reflectometer measurement data

    :param ods: an OMAS ODS instance

    :param pulse: int
    """

    ods1 = ODS()
    unwrap(reflectometer_hardware)(ods1, pulse=pulse)

    # fetch
    TDIs = {}
    for k in ods1['reflectometer_profile.channel']:
        identifier = ods1[f'reflectometer_profile.channel.{k}.identifier'].upper()
        path = f'\\ELECTRONS::TOP.REFLECT.{identifier}.PROCESSED:'
        TDIs[f'{identifier}_frequency'] = path + 'FREQUENCY'
        TDIs[f'{identifier}_phase'] = path + 'PHASE'
        TDIs[f'{identifier}_time'] = path + 'TIME'
    TDIs['full_profile_time'] = f'\\ELECTRONS::TOP.REFLECT.FULL_PROF:TIME'
    TDIs['full_profile_R'] = f'\\ELECTRONS::TOP.REFLECT.FULL_PROF:R'
    TDIs['full_profile_density'] = f'\\ELECTRONS::TOP.REFLECT.FULL_PROF:DENSITY'

    provider = ods.get_mds_provider('d3d')
    data = provider.raw('ELECTRONS', pulse, TDIs)

    # assign
    time = None
    for k in ods1['reflectometer_profile.channel']:
        identifier = ods1[f'reflectometer_profile.channel.{k}.identifier'].upper()

        if isinstance(data[f'{identifier}_time'], Exception):
            printe(f'WARNING: reflectometer data is missing for {identifier}')
            continue

        time_ = data[f'{identifier}_time']/1e3 #s
        freq = data[f'{identifier}_frequency'] #Hz
        phase = data[f'{identifier}_phase'].T #rad

        if np.size(phase) < 3:
            printe(f'WARNING: reflectometer data is missing for {identifier}')
            continue

        # ensure all bands have equal size - sometimes a single slice can miss
        if time is None:
            time = time_
        else:
            it = np.minimum(time_.searchsorted(time), len(time)-1)
            phase = phase[it]
        
        invalid = np.any(np.abs(phase) > 2e3,axis=1)
        phase[invalid] = 0

        ods[f'reflectometer_profile.channel.{k}.phase.time'] = time
        ods[f'reflectometer_profile.channel.{k}.frequencies'] = freq
        ods[f'reflectometer_profile.channel.{k}.phase.data'] = phase.T

    if isinstance(data['full_profile_time'], Exception):
        printe('WARNING: reflectometer density is missing')
        return
    _time = data['full_profile_time']/1e3
    R = data['full_profile_R'].T
    density = data['full_profile_density'].T

    if np.size(_time) < 3:
        printe('WARNING: reflectometer density is missing')
        return

    if time is None:
        it = np.arange(_time.shape[0])
    else:
        it = np.argmin(abs(_time - time[:,None]),axis=1)

    ods[f'reflectometer_profile.position.r'] = R[it].T
    ods[f'reflectometer_profile.position.z'] = 0.0254 + 0 * R[it].T
    # TODO: add todoidal position
    #ods[f'reflectometer_profile.position.phi'] = ... + 0 * R[it].T
    ods[f'reflectometer_profile.n_e.time'] = _time[it]
    ods[f'reflectometer_profile.n_e.data'] = density[it].T


# ================================
@machine_mapping_function(__regression_arguments__, pulse=194306)
def summary(ods, pulse):
    with omas_environment(ods):

        # prad_tot
        provider = ods.get_mds_provider('d3d')
        try: # eg for 133221
            prad_tot_data = provider.data("BOLOM", pulse, "\\BOLOM::PRAD_TOT")
            prad_tot_time = provider.dim_of("BOLOM", pulse, "\\BOLOM::PRAD_TOT", 0)
            ods['summary.time'] = prad_tot_time/1000.0
            ods['summary.global_quantities.power_radiated_inside_lcfs.value'] = -prad_tot_data
        except Exception:
            TDIs = {} # eg for 194306
            TDIs["prad_tot.data"] = f"ptdata2(\"prad_tot\",{pulse})"
            TDIs["prad_tot.time"] = f"dim_of(ptdata2(\"prad_tot\",{pulse}),0)"
            data = provider.raw(None, pulse, TDIs)
            ods['summary.time'] = data["prad_tot.time"] / 1000.0
            ods['summary.global_quantities.power_radiated_inside_lcfs.value'] = -data["prad_tot.data"]

if __name__ == '__main__':
    # Test ALL machine mapping functions (skip OMFIT-dependent ones in test environments)
    test_machine_mapping_functions('d3d', __all__, globals(), locals(), compare_to_toksearch=True)
    
    # Backend comparison testing (new feature)
    # Uncomment the line below to test backend consistency for compatible functions
    # test_machine_mapping_functions('d3d', __all__, globals(), locals(), compare_to_toksearch=True)
