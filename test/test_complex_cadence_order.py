"""ON/OFF flags of complex cadences: independent of the list order, and per set of files."""
import h5py
import numpy as np

from turbo_seti.find_event.find_event_pipeline import find_event_pipeline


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

HEADER = """# -------------------------- o --------------------------
# File ID: {name}.h5
# -------------------------- o --------------------------
# Source:{source}
# MJD: {mjd:18.12f}\tRA: 17h10m03.984s\tDEC: 12d10m58.8s
# DELTAT:  18.253611\tDELTAF(Hz):  -2.793968\tmax_drift_rate:   4.000000\tobs_length: 292.057776
# --------------------------
# Top_Hit_#
# --------------------------
"""
TSTART, STEP = 57650.78, 330.0  # MJD, s


def write_scan(directory, name, source, number, hits=()):
    """Write one scan (.h5 and .dat); hits is a list of (drift rate, frequency)."""
    mjd = TSTART + number * STEP / 86400
    write_h5(directory / (name + '.h5'), np.ones((16, 1024), dtype='f4'), tstart=mjd, source=source)
    with open(directory / (name + '.dat'), 'w') as fh:
        fh.write(HEADER.format(name=name, source=source, mjd=mjd))
        for i, (drift, freq) in enumerate(hits, 1):
            fh.write(f'{i:06d}\t{drift:.6f}\t50.0\t{freq:.6f}\t{freq:.6f}\t1\t{freq:.6f}\t{freq:.6f}\t0.0\t0.0\t0\t1\n')


def run(directory, sources, order=lambda names: names, number_in_cadence=None):
    names = []
    for i, source in enumerate(sources):
        drift, freq = (0.5, 8420.99) if source == 'TARGET' else (0.3, 8420.995)
        names.append(f'{source}_{i}')
        write_scan(directory, names[-1], source, i, [(drift, freq + drift * STEP * i / 1e6)])
    for ext in ('dat', 'h5'):
        (directory / (ext + '.lst')).write_text(''.join(f'{directory}/{name}.{ext}\n' for name in order(names)))
    return find_event_pipeline(str(directory / 'dat.lst'), str(directory / 'h5.lst'), filter_threshold=2,
                               number_in_cadence=number_in_cadence or len(sources),
                               on_source_complex_cadence='TARGET', saving=False)


def test_list_order_does_not_matter(tmp_path):
    sources = ['TARGET', 'CAL1', 'TARGET', 'CAL2', 'TARGET', 'CAL3']
    for order in (list, sorted):
        directory = tmp_path / order.__name__
        directory.mkdir()
        events = run(directory, sources, order)
        assert list(events['FileID']) == ['TARGET_0.h5', 'TARGET_2.h5', 'TARGET_4.h5']


def test_each_set_has_its_own_flags(tmp_path):
    events = run(tmp_path, ['TARGET', 'CAL', 'TARGET', 'CAL', 'CAL', 'TARGET', 'CAL', 'TARGET'], number_in_cadence=4)
    assert set(events['Source']) == {'TARGET'}
    assert len(events) == 4
