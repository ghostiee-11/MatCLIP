#!/usr/bin/env python3
"""Fast data prep: skip large structures, generate XRD for everything else."""
import json, numpy as np, warnings
from pathlib import Path
from sklearn.model_selection import train_test_split
from pymatgen.core import Structure
from pymatgen.analysis.diffraction.xrd import XRDCalculator
warnings.filterwarnings('ignore')

raw = Path('data/raw/mp_data_n10000_stableTrue.json')
if not raw.exists():
    raw = Path('data/raw/mp_data_n3000_stableTrue.json')
print(f'Loading {raw}')
with open(raw) as f:
    materials = json.load(f)
print(f'Total raw: {len(materials)}')

calc = XRDCalculator(wavelength='CuKa')
two_theta = np.linspace(5, 90, 512)
sigma = 0.3

xrd_list, valid_idx = [], []
for i, mat in enumerate(materials):
    try:
        s = Structure.from_dict(mat['structure_dict'])
        if s.num_sites > 100:
            continue
        pattern = calc.get_pattern(s, two_theta_range=(5, 90))
        signal = np.zeros(512)
        for pos, inten in zip(pattern.x, pattern.y):
            signal += inten * np.exp(-0.5 * ((two_theta - pos) / sigma) ** 2)
        mx = signal.max()
        if mx > 0:
            signal /= mx
        xrd_list.append(signal.astype(np.float32))
        valid_idx.append(i)
        if len(valid_idx) % 500 == 0:
            print(f'  {len(valid_idx)} XRD patterns done...')
    except:
        pass

materials = [materials[i] for i in valid_idx]
xrd_patterns = np.array(xrd_list)
print(f'Generated {len(xrd_patterns)} XRD patterns')

# Text descriptions
for mat in materials:
    f = mat.get('formula', '?')
    cs = mat.get('crystal_system', '')
    sg = mat.get('space_group', '')
    bg = mat.get('band_gap')
    im = mat.get('is_metal')
    elems = mat.get('elements', [])
    ne = mat.get('nelements', 0)
    desc = f'{f} is a {cs} material with space group {sg}.'
    if ne == 1:
        desc += f' It is an elemental substance ({elems[0]}).'
    elif ne == 2:
        desc += f' It is a binary compound of {" and ".join(elems)}.'
    elif ne == 3:
        desc += f' It is a ternary compound of {", ".join(elems)}.'
    elif ne > 3:
        desc += f' It contains {ne} elements: {", ".join(elems)}.'
    if bg is not None:
        if im or bg == 0:
            desc += ' It is metallic with no band gap.'
        elif bg <= 1:
            desc += f' It is a narrow-gap semiconductor (band gap {bg:.2f} eV).'
        elif bg <= 3:
            desc += f' It is a semiconductor (band gap {bg:.2f} eV).'
        else:
            desc += f' It is a wide-gap insulator (band gap {bg:.2f} eV).'
    mag = mat.get('is_magnetic')
    tmag = mat.get('total_magnetization')
    if mag and tmag:
        desc += f' It is magnetic (magnetization {tmag:.1f} uB).'
    elif mag:
        desc += ' It exhibits magnetic ordering.'
    elif mag is not None:
        desc += ' It is non-magnetic.'
    fe = mat.get('formation_energy')
    if fe is not None:
        desc += f' Formation energy: {fe:.3f} eV/atom.'
    dens = mat.get('density')
    if dens:
        desc += f' Density: {dens:.2f} g/cm3.'
    mat['text_description'] = desc

# Split
idx = np.arange(len(materials))
trv, tst = train_test_split(idx, test_size=0.1, random_state=42)
trn, val = train_test_split(trv, test_size=0.111, random_state=42)
print(f'Split: train={len(trn)}, val={len(val)}, test={len(tst)}')

proc = Path('data/processed')
proc.mkdir(parents=True, exist_ok=True)
for name, sp in [('train', trn), ('val', val), ('test', tst)]:
    with open(proc / f'{name}.json', 'w') as out:
        json.dump([materials[i] for i in sp], out, default=str)
    np.save(proc / f'{name}_xrd.npy', xrd_patterns[sp])
    print(f'Saved {name}: {len(sp)}')
print('DATA READY!')
