r"""
CPU search of one block of drift rates.

It does the same sums as filling the tree (`populate_tree`), summing it (`_taylor_tree._core_numba.flt`)
and looking for hits (`hitsearch`), in the same order and with the same precision, so the results are
the same. The difference is that it works on a few thousand frequencies at a time. These fit into the
processor's cache, while a whole coarse channel of 2**20 frequencies does not.
"""
import numpy as np
from numba import jit

from turbo_seti.find_doppler.kernels._bitrev import bitrev

# Number of frequencies searched at a time. The speed changes little between 1024 and 4096.
TILE_WIDTH = 2048


@jit(nopython=True)
def _add_pair(in1, in2, out1, out2, delay, length):
    r"""Add the partial sums `in1` and `in2`, with `in2` shifted by `delay` (out1) and by `delay + 1` (out2)."""
    in1 = in1[:length]
    shifted = in2[delay:delay + length]
    shifted_1 = in2[delay + 1:delay + 1 + length]
    out1 = out1[:length]
    out2 = out2[:length]
    for i in range(length):
        out1[i] = in1[i] + shifted[i]
    for i in range(length):
        out2[i] = in1[i] + shifted_1[i]


@jit(nopython=True, error_model="numpy")   # as in NumPy, division by a standard deviation of 0 gives inf or nan
def _count_hits(sums, median, stddev, snr):
    count = 0
    for i in range(len(sums)):
        count += (sums[i] - median) / stddev > snr
    return count


@jit(nopython=True, error_model="numpy")
def search_block(spectra, roll, drift_rates, rows, reverse, median, stddev, snr,
                 maxsnr, maxdrift, tile_width=TILE_WIDTH):
    r"""
    Search one coarse channel for hits at the drift rates of one drift block.

    Parameters
    ----------
    spectra : ndarray, shape (number of time steps, number of frequencies)
        The number of time steps is a power of 2. For negative drift rates, the caller reverses the
        frequency axis.
    roll : int
        Shift of each spectrum against the one before it, in fine channels (0 or more).
    drift_rates : ndarray of float
        The drift rates to be searched, in this order.
    rows : ndarray of int
        For each of them, its row in the summed tree.
    reverse : bool
        True if the frequency axis of `spectra` is reversed.
    median, stddev : same type as `spectra`
        Statistics of the coarse channel.
    snr : float
        The signal to noise ratio that a hit must exceed, in the precision in which it is to be compared.
    maxsnr, maxdrift : ndarray
        Highest signal to noise ratio so far at each frequency and its drift rate. Updated in place.
    tile_width : int
        Number of frequencies searched at a time. It does not change the result.

    Returns
    -------
    n_hits : int
        Number of sums that exceed the threshold.
    """
    tsteps, fftlen = spectra.shape
    nstages = 0
    while 2 ** nstages < tsteps:
        nstages += 1

    # A sum that starts at frequency i needs the data up to i + tsteps.
    tree = np.zeros((tsteps, tile_width + tsteps), spectra.dtype)
    work = np.zeros((tsteps, tile_width + tsteps), spectra.dtype)
    n_hits = 0

    for start in range(0, fftlen, tile_width):
        width = min(tile_width, fftlen - start)
        filled = min(width + tsteps, fftlen - start)

        # Fill the tree. Rolled spectra continue at the other end of the coarse channel.
        for i in range(tsteps):
            first = (start + roll * i) % fftlen
            n = min(filled, fftlen - first)
            tree[i, :n] = spectra[i, first:first + n]
            if n < filled:
                tree[i, n:filled] = spectra[i, :filled - n]

        # Sum the tree. As in flt(), the last `tsteps` frequencies of the channel are not summed.
        nmem = 1
        for stage in range(nstages):
            nmem *= 2
            length = max(0, min(filled - nmem // 2, fftlen - tsteps - start))
            for section in range(0, tsteps, nmem):
                for delay in range(nmem // 2):
                    row1 = bitrev(2 * delay, stage + 1) + section
                    row2 = bitrev(2 * delay + 1, stage + 1) + section
                    _add_pair(tree[row1], tree[row2], work[row1], work[row2], delay, length)
                    work[row1, length:filled] = tree[row1, length:filled]
                    work[row2, length:filled] = tree[row2, length:filled]
            tree, work = work, tree

        # Look for hits.
        for k in range(len(drift_rates)):
            sums = tree[rows[k], :width]
            count = _count_hits(sums, median, stddev, snr)
            if count == 0:
                continue
            n_hits += count
            for i in range(width):
                this_snr = (sums[i] - median) / stddev
                if this_snr > snr:
                    index = fftlen - 1 - (start + i) if reverse else start + i
                    if this_snr > maxsnr[index]:
                        maxsnr[index] = this_snr
                        maxdrift[index] = drift_rates[k]

    return n_hits
