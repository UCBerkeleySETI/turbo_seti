"""Drift rates up to max_drift must be searched."""
import h5py
import numpy as np
import pytest

from turbo_seti.find_doppler.find_doppler import FindDoppler


DF, DT = 2.7939677238464355, 18.253611008  # Hz, s


def write_h5(path, data, foff_hz=-DF, fch1=8421.0, tstart=57650.78, source='SYNTHETIC'):
    """Write a small filterbank HDF5 file; data has the shape (time, frequency)."""
    header = dict(fch1=fch1, foff=foff_hz / 1e6, nchans=data.shape[1], nifs=1, nbits=8 * data.dtype.itemsize,
                  tsamp=DT, tstart=tstart, source_name=source, src_raj='17:10:03.984', src_dej='12:10:58.8',
                  machine_id=20, telescope_id=6, data_type=1, ibeam=1, nbeams=1, az_start=0.0, za_start=0.0,
                  rawdatafile='synthetic')
    with h5py.File(str(path), 'w') as h5:
        h5.attrs['CLASS'] = 'FILTERBANK'
        h5.attrs['VERSION'] = '1.0'
        dset = h5.create_dataset('data', data=data[:, None, :])
        for key, value in header.items():
            dset.attrs[key] = value


def noise_and_tone(start, channels_per_step, power=100, tsteps=16, nchans=8192):
    data = np.random.default_rng(1).normal(60, 10, (tsteps, nchans))
    for i in range(tsteps):
        chan = int(round(start + channels_per_step * i))
        if 0 <= chan < nchans:
            data[i, chan] += power
    return data.clip(0, 255).round().astype('f4')


def search(tmp_path, data, **kwargs):
    """Search the data; return a list of (index, drift rate, SNR)."""
    name = 'synthetic{}'.format(len(list(tmp_path.glob('*.h5'))))
    write_h5(tmp_path / (name + '.h5'), data)
    FindDoppler(str(tmp_path / (name + '.h5')), out_dir=str(tmp_path), n_coarse_chan=1, **kwargs).search()
    lines = (tmp_path / (name + '.dat')).read_text().splitlines()
    rows = [line.split() for line in lines if not line.startswith('#')]
    return [(int(row[5]), float(row[1]), float(row[2])) for row in rows]


@pytest.mark.parametrize('drift_rate, max_drift', [(3.95, 4), (-3.95, 4), (9.9, 10), (-9.9, 10)])
def test_drift_rate_close_to_max_drift(tmp_path, drift_rate, max_drift):
    hits = search(tmp_path, noise_and_tone(4000, -drift_rate * DT / DF), max_drift=max_drift, snr=20)
    assert len(hits) == 1
    assert hits[0][0] == 4000
    assert abs(hits[0][1] - drift_rate) < 0.011
