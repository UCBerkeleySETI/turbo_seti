r"""
The CPU search of a drift block (kernels/_drift_block) must give exactly the results of
filling the tree, summing it with flt() and searching every spectrum for hits.
"""
import logging

import h5py
import numpy as np
import pytest

from turbo_seti.find_doppler.find_doppler import FindDoppler
from turbo_seti.find_doppler.kernels import Kernels
from turbo_seti.find_doppler.kernels._drift_block import search_block

SNR = 3.0


def make_spectra(tsteps, fftlen, float_type, seed=1):
    r""" Noise and a few drifting tones """
    rng = np.random.default_rng(seed)
    spectra = rng.normal(100.0, 10.0, (tsteps, fftlen))
    for start, slope in ((0.02, 0.0), (0.3, 2.5), (0.6, -1.25), (0.97, 0.5), (0.99, 3.0)):
        channels = (start * fftlen + slope * np.arange(tsteps)).astype(int) % fftlen
        spectra[np.arange(tsteps), channels] += 60.0
    return spectra.astype(float_type)


def reference(kernels, spectra, roll, drift_rates, reverse, median, stddev, maxsnr, maxdrift):
    r""" The same search with the full tree, as in the GPU mode of search_coarse_channel() """
    tsteps, fftlen = spectra.shape
    tree = np.concatenate([np.roll(spectra[i], -roll * i) for i in range(tsteps)])
    tree = kernels.tt.flt(tree, tsteps)
    n_hits = 0
    for k, drift_rate in enumerate(drift_rates):
        snr = (kernels.get_spectrum(tree, tsteps, fftlen, k) - median) / stddev
        if reverse:
            snr = snr[::-1]
        n_hits += (snr > SNR).sum()
        better = (snr > SNR) & (snr > maxsnr)
        maxsnr[better] = snr[better]
        maxdrift[better] = drift_rate
    return n_hits


@pytest.mark.parametrize("precision", [1, 2])
@pytest.mark.parametrize("tsteps, fftlen, tile_width", [
    (2, 1000, 300), (4, 4096, 2048), (16, 4096, 1000), (16, 5000, 8192), (32, 8192, 2048), (64, 6000, 100),
])
def test_same_as_full_tree(tsteps, fftlen, tile_width, precision):
    r""" Tiles that do and don't divide the channel evenly, and tiles larger than the channel """
    kernels = Kernels(gpu_backend=False, precision=precision)
    spectra = make_spectra(tsteps, fftlen, kernels.float_type)
    band = spectra.sum(axis=0)
    median, stddev = kernels.float_type(np.median(band)), kernels.float_type(band.std())
    rows = np.array([kernels.bitrev(k, int(np.log2(tsteps))) for k in range(tsteps)])
    found = [np.zeros(fftlen, kernels.float_type) for _ in range(2)]
    expected = [np.zeros(fftlen, kernels.float_type) for _ in range(2)]
    n_found = n_expected = 0

    for reverse in (True, False):
        data = np.ascontiguousarray(spectra[:, ::-1]) if reverse else spectra
        for roll in range(4):
            drift_rates = (-1 if reverse else 1) * (roll * (tsteps - 1) + np.arange(tsteps)) * 0.01
            n_found += search_block(data, roll, drift_rates, rows, reverse, median, stddev,
                                    kernels.float_type(SNR), *found, tile_width)
            n_expected += reference(kernels, data, roll, drift_rates, reverse, median, stddev, *expected)

    assert n_expected > 0
    assert n_found == n_expected
    np.testing.assert_array_equal(found[0], expected[0])
    np.testing.assert_array_equal(found[1], expected[1])


def write_h5(path, data, foff):
    r""" A filterbank file with one coarse channel """
    header = dict(fch1=1500.0, foff=foff, nchans=data.shape[1], tsamp=1.0, tstart=57000.0, nifs=1, nbits=32,
                  machine_id=20, telescope_id=6, data_type=1, nbeams=1, ibeam=1, az_start=0.0, za_start=0.0,
                  src_raj=1.0, src_dej=1.0, source_name=np.bytes_("test"), rawdatafile=np.bytes_("test"))
    with h5py.File(path, "w") as h5:
        h5.attrs["CLASS"] = np.bytes_("FILTERBANK")
        h5.attrs["VERSION"] = np.bytes_("1.0")
        dataset = h5.create_dataset("data", data=data[:, None, :].astype(np.float32))
        for key, value in header.items():
            dataset.attrs[key] = value


def dat_lines(path, out_dir, log_level, **kwargs):
    r""" The hits that FindDoppler writes """
    out_dir.mkdir()
    FindDoppler(str(path), out_dir=str(out_dir), log_level_int=log_level, n_coarse_chan=1, **kwargs).search(n_partitions=1)
    return [line for line in open(out_dir / path.name.replace(".h5", ".dat")) if not line.startswith("#")]


def noise(tsteps):
    return make_spectra(tsteps, 4096, np.float32)


def flat(tsteps):
    r""" The standard deviation is 0: every sum above the median has an infinite signal to noise ratio """
    data = np.ones((tsteps, 4096))
    data[0, 11] = 20.0
    return data


def threshold(tsteps):
    r""" One sum is 2**24 + 4 times the standard deviation. The threshold 2**24 + 3 has no single precision value. """
    data = np.zeros((tsteps, 4096))
    data[0] = np.where(np.arange(4096) % 2, 11.0, 9.0)
    data[0, 10] = 0.0
    data[0, 11] = 2.0**24 + 14
    return data


def padded_spike(tsteps):
    r""" With flagging, padding turns the median into a double """
    data = np.full((tsteps, 4096), 0.1)
    data[0] = np.where(np.arange(4096) % 2, 11.0, 9.0)
    data[0, 10] = 0.0
    data[0, 11] = 1000.0
    return data


@pytest.mark.parametrize("foff", [1e-6, -1e-6])
@pytest.mark.parametrize("make, tsteps, kwargs", [
    (noise, 16, dict(snr=5)),
    (noise, 16, dict(snr=5.0, min_drift=0.05, max_drift=0.2, gpu_backend=False, precision=2)),
    (noise, 13, dict(snr=5, max_drift=0.7)),
    (noise, 16, dict(snr=np.float64(4.99999999), flagging=True)),
    (flat, 4, dict(snr=5)),
    (threshold, 4, dict(snr=2**24 + 3, min_drift=0)),
    (threshold, 4, dict(snr=np.float64(2**24 + 3), min_drift=0)),
    (padded_spike, 3, dict(snr=5, min_drift=0, flagging=True)),
])
def test_same_dat_file(tmp_path, make, tsteps, kwargs, foff):
    r""" With log level DEBUG, FindDoppler searches the full tree """
    path = tmp_path / "test.h5"
    write_h5(path, make(tsteps), foff)
    kwargs = dict(dict(max_drift=0.4), **kwargs)
    found = dat_lines(path, tmp_path / "new", logging.ERROR, **kwargs)
    expected = dat_lines(path, tmp_path / "old", logging.DEBUG, **kwargs)
    assert found == expected
    # The precision in which a sum is compared with this threshold depends on the version of NumPy.
    assert len(expected) > 0 or make is threshold
