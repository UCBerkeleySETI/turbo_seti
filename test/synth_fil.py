r"""
Small synthetic filterbank files for the opt-in search options.

Nothing here downloads data. Each file is one coarse channel: an optional
smooth passband, radiometer noise and optional tones. Strength is given in
radiometer units: the S/N of the tone's power summed along its true track,
against the noise of the same sum.
"""

import struct

import numpy as np

FOFF_MHZ = -2.7939677238464355e-06  # 2.79 Hz channels, as in Breakthrough Listen high-resolution products
TSAMP_S = 18.253611008


def _string(f, text):
    raw = text.encode()
    f.write(struct.pack('<i', len(raw)))
    f.write(raw)


def write_fil(path, data, fch1=8000.0, foff=FOFF_MHZ, tsamp=TSAMP_S, tstart=60000.0, source='SYNTH'):
    r"""Write `data` (n_int x n_chan) as a 32-bit sigproc filterbank file."""
    n_chan = data.shape[1]
    with open(path, 'wb') as f:
        _string(f, 'HEADER_START')
        for key, val in (('telescope_id', 6), ('machine_id', 10), ('data_type', 1), ('nbits', 32),
                         ('nifs', 1), ('nchans', n_chan)):
            _string(f, key)
            f.write(struct.pack('<i', val))
        _string(f, 'source_name')
        _string(f, source)
        for key, val in (('fch1', fch1), ('foff', foff), ('tstart', tstart), ('tsamp', tsamp),
                         ('src_raj', 0.0), ('src_dej', 0.0), ('az_start', 0.0), ('za_start', 0.0)):
            _string(f, key)
            f.write(struct.pack('<d', val))
        _string(f, 'HEADER_END')
        np.asarray(data, dtype='<f4').tofile(f)


def passband(n_chan, edge=0.85, order=24, ripple=0.05):
    r"""A smooth gain: flat in the middle, falling off near both edges."""
    x = np.linspace(-1.0, 1.0, n_chan)
    return (1.0 + ripple * np.cos(3.0 * np.pi * x)) / (1.0 + (np.abs(x) / edge) ** order)


def make(n_int=16, n_chan=4096, seed=1, gain=None, tones=(), level=1000.0, n_avg=1000):
    r"""
    Return (data, sigma): data is n_int x n_chan float32; sigma is the per-sample
    radiometer noise by channel, level*gain/sqrt(n_avg).

    tones: iterable of (chan0, channels_per_integration, snr). The tone sits in
    channel round(chan0 + rate*t) in integration t, and its power summed over all
    integrations is snr times the noise of that sum (sigma*sqrt(n_int)).
    """
    rng = np.random.default_rng(seed)
    if gain is None:
        gain = np.ones(n_chan)
    mean = level * gain
    sigma = mean / np.sqrt(n_avg)
    data = mean[None, :] + rng.standard_normal((n_int, n_chan)) * sigma[None, :]
    for chan0, rate, snr in tones:
        for t in range(n_int):
            c = int(round(chan0 + rate * t))
            if 0 <= c < n_chan:
                data[t, c] += snr * sigma[c] / np.sqrt(n_int)
    return data.astype(np.float32), sigma


def read_hits(dat_path):
    r"""Return the hit rows of a .dat file as a list of dicts (drift, snr, index)."""
    rows = []
    with open(dat_path) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            cols = line.split()
            rows.append({'drift': float(cols[1]), 'snr': float(cols[2]), 'freq': float(cols[3]),
                         'index': int(cols[5])})
    return rows
