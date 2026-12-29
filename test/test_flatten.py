r"""
Tests for the opt-in passband flattening (FindDoppler flatten).

Synthetic data only; nothing is downloaded. Strengths are in radiometer units: a tone
of strength S adds S times the noise of the sum along its own track. The defaults must
leave the output unchanged.
"""

import logging
import struct

import numpy as np
import pytest

from synth_fil import make, passband, write_fil, read_hits, _string, FOFF_MHZ, TSAMP_S
from turbo_seti.find_doppler.find_doppler import FindDoppler
from turbo_seti.find_doppler.helper_functions import (comp_stats, estimate_passband, passband_block_width,
                                                      robust_stats, PASSBAND_MIN_GAIN)
from turbo_seti.find_doppler.seti_event import main as turboseti_main

N_INT = 16
N_CHAN = 32768           # 1024 blocks of 32 fine channels, the block count of a full-size coarse channel
CENTRE = 16000
EDGE = 600               # the synthetic passband is about 0.07 of its mid-channel value here
STRENGTH = 30.0
RATE = 1.0               # fine channels per integration: on the search grid, so the whole tone is collected


def _search(tmp_path, name, data, flatten, snr=10.0):
    out = tmp_path / name
    out.mkdir()
    fil = str(out / (name + '.fil'))
    write_fil(fil, data)
    FindDoppler(fil, max_drift=0.2, snr=snr, out_dir=str(out) + '/', n_coarse_chan=1,
                log_level_int=logging.WARNING, flatten=flatten).search()
    return str(out / (name + '.dat')), str(out / (name + '.log'))


def _near(hits, chan, width=40):
    return [h for h in hits if abs(h['index'] - chan) <= width]


# ---------------------------------------------------------------- the passband estimate

def test_block_width_scales_with_the_channel():
    assert passband_block_width(1048576) == 1024
    assert passband_block_width(N_CHAN) == 32
    assert passband_block_width(4096) == 32


def test_passband_estimate_follows_a_smooth_passband_to_both_ends():
    true = passband(N_CHAN)
    gain, n_floor = estimate_passband(1000.0 * true)
    ratio = gain / (true / np.median(true))
    assert n_floor == 0
    assert gain.shape == (N_CHAN,)
    assert np.abs(ratio - 1.0).max() < 5e-4
    # The outermost half blocks lie beyond the last block centres, where the passband is steepest.
    assert np.abs(ratio[:64] - 1.0).max() < 5e-4
    assert np.abs(ratio[-64:] - 1.0).max() < 5e-4


def test_passband_estimate_is_not_moved_by_a_narrow_signal():
    band = 1000.0 * passband(N_CHAN)
    base, _ = estimate_passband(band)
    band[CENTRE] *= 1000.0
    band[EDGE:EDGE + 3] *= 50.0
    with_tone, _ = estimate_passband(band)
    assert np.abs(with_tone / base - 1.0).max() < 1e-3


def test_passband_estimate_with_dead_channels_stays_finite_and_positive():
    band = 1000.0 * passband(N_CHAN)
    band[5000:5200] = 0.0          # whole blocks with a zero median are left out of the fit
    band[9000:9010] = np.nan
    gain, _ = estimate_passband(band)
    assert np.isfinite(gain).all()
    assert gain.min() >= PASSBAND_MIN_GAIN
    # The fit runs straight across the dead blocks, and the block that is half dead
    # (5184 to 5215) does not pull it down.
    assert abs(gain[5100] / gain[4990] - 1.0) < 0.01
    assert abs(gain[5210] / gain[5230] - 1.0) < 0.01


def test_passband_estimate_floors_the_gain():
    band = np.ones(N_CHAN)
    band[:320] = 1e-6
    gain, n_floor = estimate_passband(band)
    assert gain.min() == PASSBAND_MIN_GAIN
    assert n_floor >= 256


def test_passband_estimate_needs_enough_channels_and_takes_any_length():
    with pytest.raises(ValueError):
        estimate_passband(np.ones(127))
    gain, _ = estimate_passband(np.ones(128))
    assert np.allclose(gain, 1.0)
    gain, _ = estimate_passband(np.linspace(1.0, 2.0, 5001))
    assert gain.shape == (5001,)
    assert np.all(np.diff(gain) > 0)


def test_passband_estimate_gives_none_without_two_usable_blocks():
    assert estimate_passband(np.zeros(4096)) == (None, 0)
    assert estimate_passband(-np.ones(4096)) == (None, 0)


# ---------------------------------------------------------------- the spread

def test_robust_spread_is_the_gaussian_sigma_and_the_default_is_not():
    noise = np.random.default_rng(3).standard_normal(200000)
    assert abs(robust_stats(noise)[1] - 1.0) < 0.02
    assert abs(comp_stats(noise)[1] - 0.79) < 0.02


def test_robust_spread_on_integer_data_and_on_constant_data():
    rng = np.random.default_rng(4)
    counts = np.round(100.0 + 3.0 * rng.standard_normal(200000))
    assert abs(robust_stats(counts)[1] / 3.0 - 1.0) < 0.2
    # Coarsely quantised: more than half the values are equal, so the MAD is 0 and
    # the spread falls back to comp_stats().
    coarse = np.round(100.0 + 0.5 * rng.standard_normal(200000))
    assert robust_stats(coarse)[1] == comp_stats(coarse)[1] > 0
    # Coarser still: the central 90 percent are equal too, and all the values are used.
    coarse = np.round(100.0 + 0.3 * rng.standard_normal(200000))
    assert comp_stats(coarse)[1] == 0
    assert abs(robust_stats(coarse)[1] / 0.3 - 1.0) < 0.1
    median, spread = robust_stats(np.full(1000, 7.0))
    assert (median, spread) == (7.0, 0.0)


def test_flattened_noise_has_unit_spread_at_centre_and_edge():
    data, sigma = make(n_int=N_INT, n_chan=N_CHAN, seed=5, gain=passband(N_CHAN))
    band = data.sum(axis=0)
    gain, _ = estimate_passband(band)
    median, spread = robust_stats((data / gain.astype(data.dtype)).sum(axis=0))
    z = ((data / gain.astype(data.dtype)).sum(axis=0) - median) / spread
    outer = np.r_[0:N_CHAN // 10, N_CHAN - N_CHAN // 10:N_CHAN]
    inner = np.arange(N_CHAN // 10, N_CHAN - N_CHAN // 10)
    for part in (inner, outer):
        assert abs(z[part].mean()) < 0.1
        assert 0.93 < z[part].std() < 1.10
    # As recorded, the default spread measures the passband, not the noise.
    kappa = comp_stats(band)[1] / (sigma[N_CHAN // 2] * np.sqrt(N_INT))
    assert kappa > 5.0
    z_default = (band - comp_stats(band)[0]) / comp_stats(band)[1]
    assert z_default[outer].mean() < -1.0


# ---------------------------------------------------------------- the search

def _tones():
    return [(CENTRE, RATE, STRENGTH), (EDGE, RATE, STRENGTH)]


def test_default_misses_tones_that_flatten_reports_at_their_radiometer_strength(tmp_path):
    data, _ = make(n_int=N_INT, n_chan=N_CHAN, seed=6, gain=passband(N_CHAN), tones=_tones())
    base = read_hits(_search(tmp_path, 'a', data, flatten=False)[0])
    assert not _near(base, CENTRE) and not _near(base, EDGE)
    hits = read_hits(_search(tmp_path, 'b', data, flatten=True)[0])
    for chan in (CENTRE, EDGE):
        tone = _near(hits, chan)
        assert len(tone) == 1
        assert abs(tone[0]['snr'] - STRENGTH) < 4.0
    assert len(hits) == 2


def test_flatten_reports_nothing_in_noise_at_a_threshold_of_ten(tmp_path):
    data, _ = make(n_int=N_INT, n_chan=N_CHAN, seed=7, gain=passband(N_CHAN))
    dat, log = _search(tmp_path, 'a', data, flatten=True)
    assert read_hits(dat) == []
    text = open(log).read()
    assert 'flatten=True' in text
    assert 'flatten: coarse channel 0: passband from blocks of 32 fine channels' in text
    assert 'after flattening' in text


def test_default_log_does_not_mention_flatten(tmp_path):
    data, _ = make(n_int=N_INT, n_chan=N_CHAN, seed=7, gain=passband(N_CHAN))
    _, log = _search(tmp_path, 'a', data, flatten=False)
    text = open(log).read()
    assert 'flatten=True' not in text and 'flatten:' not in text


def test_flatten_with_dead_channels_completes_and_reports_none_there(tmp_path):
    data, _ = make(n_int=N_INT, n_chan=N_CHAN, seed=8, gain=passband(N_CHAN), tones=_tones())
    data[:, 5000:5200] = 0.0
    dat, _ = _search(tmp_path, 'a', data, flatten=True)
    text = open(dat).read().lower()
    assert 'nan' not in text and 'inf' not in text
    hits = read_hits(dat)
    assert not [h for h in hits if 4960 <= h['index'] <= 5240]
    assert len(_near(hits, CENTRE)) == 1 and len(_near(hits, EDGE)) == 1


def test_flatten_on_constant_data_completes_without_hits(tmp_path):
    data = np.full((N_INT, N_CHAN), 1000.0, dtype=np.float32)
    dat, _ = _search(tmp_path, 'a', data, flatten=True)
    assert read_hits(dat) == []


def _write_fil8(path, data):
    r"""An 8-bit sigproc filterbank file, as some archive products are."""
    with open(path, 'wb') as f:
        _string(f, 'HEADER_START')
        for key, val in (('telescope_id', 6), ('machine_id', 10), ('data_type', 1), ('nbits', 8),
                         ('nifs', 1), ('nchans', data.shape[1])):
            _string(f, key)
            f.write(struct.pack('<i', val))
        _string(f, 'source_name')
        _string(f, 'SYNTH')
        for key, val in (('fch1', 8000.0), ('foff', FOFF_MHZ), ('tstart', 60000.0), ('tsamp', TSAMP_S),
                         ('src_raj', 0.0), ('src_dej', 0.0), ('az_start', 0.0), ('za_start', 0.0)):
            _string(f, key)
            f.write(struct.pack('<d', val))
        _string(f, 'HEADER_END')
        np.clip(np.round(data), 0, 255).astype(np.uint8).tofile(f)


def test_flatten_on_an_8_bit_file(tmp_path):
    # Level 100 and noise 3.2 counts in mid-channel; near the edges the counts are nearly constant.
    data, _ = make(n_int=N_INT, n_chan=N_CHAN, seed=9, gain=passband(N_CHAN), level=100.0,
                   tones=[(CENTRE, RATE, STRENGTH)])
    out = tmp_path / 'a'
    out.mkdir()
    fil = str(out / 'a.fil')
    _write_fil8(fil, data)
    FindDoppler(fil, max_drift=0.2, snr=10.0, out_dir=str(out) + '/', n_coarse_chan=1,
                log_level_int=logging.WARNING, flatten=True).search()
    hits = read_hits(str(out / 'a.dat'))
    tone = _near(hits, CENTRE)
    assert len(tone) == 1
    assert abs(tone[0]['snr'] - STRENGTH) < 6.0
    # A known limit: hits at the edges, where few counts are rounded. None may lie further inside.
    assert all(min(h['index'], N_CHAN - h['index']) < N_CHAN // 20 for h in hits if h not in tone)


def test_command_line_option(tmp_path):
    data, _ = make(n_int=N_INT, n_chan=N_CHAN, seed=6, gain=passband(N_CHAN), tones=_tones())
    fil = str(tmp_path / 'a.fil')
    write_fil(fil, data)
    turboseti_main([fil, '-M', '0.2', '-s', '10', '-o', str(tmp_path) + '/', '-n', '1', '-l', 'warning',
                    '--flatten', 'y'])
    assert len(read_hits(str(tmp_path / 'a.dat'))) == 2
    assert 'flatten=True' in open(str(tmp_path / 'a.log')).read()


# ---------------------------------------------------------------- damaged data

def test_flatten_with_a_dead_edge_reports_nothing_there(tmp_path):
    # Half of the outermost block is dead: its median, and with it the line continued to the end
    # of the channel, must come from the live channels alone.
    data, _ = make(n_int=N_INT, n_chan=4096, seed=10)
    data[:, :16] = 0.0
    data[:, -24:] = 0.0
    assert read_hits(_search(tmp_path, 'a', data, flatten=True)[0]) == []


def test_passband_estimate_uses_the_live_channels_only():
    band = 1000.0 * passband(N_CHAN)
    base, _ = estimate_passband(band)
    dead = band.copy()
    dead[:16] = 0.0                 # half of the first block
    dead[-8:] = np.nan              # a quarter of the last one
    dead[7000:7030] = 0.0
    gain, _ = estimate_passband(dead)
    assert np.abs(gain / base - 1.0).max() < 0.02


@pytest.mark.parametrize('with_nan', [False, True])
def test_flatten_leaves_flagged_time_steps_out_of_the_passband(tmp_path, with_nan):
    # Flagging replaces a time step with a spike (more than 100 time steps are needed for one to
    # stand out by 10 sigma). The spike must not shape the passband by which the others are divided.
    n_int = 128
    data, sigma = make(n_int=n_int, n_chan=8192, seed=11, tones=[(4000, 0.25, STRENGTH)])
    shape = np.random.default_rng(12).uniform(0.2, 5.0, 8192 // 32).repeat(32)
    data[40] *= 1000.0 * shape
    if with_nan:
        data[6, 500] = np.nan
    out = tmp_path / 'a'
    out.mkdir()
    fil = str(out / 'a.fil')
    write_fil(fil, data)
    FindDoppler(fil, max_drift=0.05, snr=10.0, out_dir=str(out) + '/', n_coarse_chan=1, flagging=True,
                log_level_int=logging.WARNING, flatten=True).search()
    assert 'Found spikes in the time series' in open(str(out / 'a.log')).read()
    tone = _near(read_hits(str(out / 'a.dat')), 4000)
    assert len(tone) == 1
    assert abs(tone[0]['snr'] - STRENGTH) < 4.0


@pytest.mark.parametrize('n_chan, first', [(4096, 16), (4096, 9), (2048, 9)])
def test_flatten_with_a_dead_stretch_next_to_the_edge_reports_nothing(tmp_path, n_chan, first):
    # The live channels of a block do not lie around the block's centre, or not around their own mean.
    data, _ = make(n_int=N_INT, n_chan=n_chan, seed=10, gain=passband(n_chan))
    data[:, first:first + 16] = 0.0
    assert read_hits(_search(tmp_path, 'a', data, flatten=True)[0]) == []


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_flatten_with_a_bad_value_still_finds_the_tones(tmp_path, bad):
    data, _ = make(n_int=N_INT, n_chan=N_CHAN, seed=13, gain=passband(N_CHAN), tones=_tones())
    data[3, 20000] = bad
    dat, _ = _search(tmp_path, 'a', data, flatten=True)
    hits = read_hits(dat)
    assert len(_near(hits, CENTRE)) == 1 and len(_near(hits, EDGE)) == 1 and len(hits) == 2


def test_flatten_with_a_gap_in_part_of_the_band(tmp_path):
    # No power in 256 fine channels during four time steps.
    data, _ = make(n_int=N_INT, n_chan=N_CHAN, seed=44, tones=[(CENTRE, RATE, STRENGTH)])
    data[0:4, 1024:1280] = 0.0
    hits = read_hits(_search(tmp_path, 'a', data, flatten=True)[0])
    assert len(hits) == 1 and _near(hits, CENTRE) == hits


def test_flatten_with_a_missing_time_step(tmp_path):
    data, _ = make(n_int=N_INT, n_chan=N_CHAN, seed=44, tones=[(CENTRE, RATE, STRENGTH)])
    data[5] = 0.0
    hits = read_hits(_search(tmp_path, 'a', data, flatten=True)[0])
    assert len(hits) == 1 and _near(hits, CENTRE) == hits


def test_flatten_with_few_live_blocks(tmp_path):
    noise, _ = make(n_int=N_INT, n_chan=4096, seed=10)
    data = np.zeros_like(noise)
    data[:, 1024:1056] = noise[:, 1024:1056]
    dat, log = _search(tmp_path, 'one', data, flatten=True)
    assert read_hits(dat) == [] and 'it is not searched' in open(log).read()
    # Two live blocks far apart in level: the line through them must not run away.
    data = np.zeros_like(noise)
    data[:, 1088:1152] = noise[:, 1088:1152]
    data[:, 1088:1120] *= 10.0
    gain, _ = estimate_passband(data.sum(axis=0))
    assert gain.max() / gain.min() < 2e3
    assert all(np.isfinite(h['snr']) for h in read_hits(_search(tmp_path, 'two', data, flatten=True)[0]))


@pytest.mark.parametrize('n_chan, first, last', [(N_CHAN, 1104, 1136), (N_CHAN, 1088, 1152), (4096, 1088, 1152)])
def test_flatten_takes_the_noise_from_the_live_channels_only(tmp_path, n_chan, first, last):
    noise, _ = make(n_int=N_INT, n_chan=n_chan, seed=10)
    data = np.zeros_like(noise)
    data[:, first:last] = noise[:, first:last]
    assert read_hits(_search(tmp_path, 'a', data, flatten=True)[0]) == []


def test_flatten_on_counts_without_noise(tmp_path):
    # Every channel has the same sum, but not every path through them.
    data = np.full((N_INT, 4096), 100.0, dtype=np.float32)
    data[0, 1000], data[15, 1000] = 101.0, 99.0
    dat, log = _search(tmp_path, 'a', data, flatten=True)
    assert read_hits(dat) == [] and 'no noise' in open(log).read()


def test_robust_spread_is_not_zero_when_a_few_values_differ():
    band = np.full(4096, 1600.0)
    band[100:103] = 1601.0          # nearly constant counts: the MAD and the default spread are both 0
    median, spread = robust_stats(band)
    assert median == 1600.0 and np.isfinite(spread) and spread > 0
