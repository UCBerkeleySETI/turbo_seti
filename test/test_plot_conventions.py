"""Panel labels, drift line and output paths of the event plots."""
import h5py
import numpy as np
import pandas as pd
import pytest

from turbo_seti.find_event import plot_event, plot_event_pipeline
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

SOURCES = ['CAL1', 'TARGET', 'CAL2', 'TARGET', 'CAL3', 'TARGET']


@pytest.fixture
def cadence(tmp_path):
    for i, source in enumerate(SOURCES):
        write_scan(tmp_path, f'{source}_{i}', source, i)
    return [str(tmp_path / f'{source}_{i}.h5') for i, source in enumerate(SOURCES)]


def test_labels_follow_the_files(tmp_path, cadence, monkeypatch):
    seen = []
    monkeypatch.setattr(plot_event, 'plot_candidate_events',
                        lambda table, files, level, names, **kwargs: seen.extend(zip(files, names)))
    pd.DataFrame([dict(Source='TARGET', Freq=8420.999, DriftRate=0.5)]).to_csv(tmp_path / 'events.csv')
    (tmp_path / 'files.lst').write_text('\n'.join(sorted(cadence)) + '\n')
    plot_event_pipeline.plot_event_pipeline(str(tmp_path / 'events.csv'), str(tmp_path / 'files.lst'), filter_spec='f3')
    assert [name for _, name in seen] == SOURCES
    assert [path for path, _ in seen] == cadence


@pytest.mark.parametrize('scan', [0, 1, 5])
def test_drift_line_is_on_the_signal(tmp_path, cadence, monkeypatch, scan):
    freq, drift = 8420.9985, 0.5
    lines = []
    monkeypatch.setattr(plot_event, 'overlay_drift', lambda f_event, *args, **kwargs: lines.append(f_event))
    monkeypatch.setattr(plot_event, 'plot_waterfall', lambda *args, **kwargs: plot_event.plt.imshow(np.eye(2)))
    table = pd.DataFrame([dict(Source='TARGET', Freq=freq + drift * STEP * scan / 1e6, DriftRate=drift,
                               MJD=TSTART + scan * STEP / 86400)])
    plot_event.plot_candidate_events(table, cadence, 'f3', SOURCES, plot_dir=str(tmp_path / 'plots'))
    expected = [freq + drift * STEP * i / 1e6 for i in range(len(cadence))]
    np.testing.assert_allclose(lines, expected, atol=1e-6, rtol=0)
    assert len(list((tmp_path / 'plots').glob('*.png'))) == 1  # in plot_dir, also without a trailing slash


def test_csv_next_to_dat_files_given_without_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_scan(tmp_path, 'on', 'TARGET', 0, [(0.5, 8420.999)])
    write_scan(tmp_path, 'off', 'CAL', 1)
    (tmp_path / 'dat.lst').write_text('on.dat\noff.dat\n')
    find_event_pipeline('dat.lst', number_in_cadence=2)
    assert (tmp_path / 'TARGET_f3_snrNone.csv').exists()
