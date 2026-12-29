#!/usr/bin/env python

import numpy as np


def chan_freq(header, fine_channel, tdwidth, ref_frame):
    r"""
    Find channel frequency.
    Note issue #98.

    Parameters
    ----------
      header :
      fine_channel :
      tdwidth :
      ref_frame :

    Returns
    -------
    chanfreq : float

    """
    fftlen = header['NAXIS1']
    chan_index = fine_channel - (tdwidth-fftlen)/2
    chanfreq = header['FCNTR'] + (chan_index - fftlen/2)*header['DELTAF']
    # apply doppler correction
    #if ref_frame == 1:
        # baryv was always 0.  What is the point?
        # chanfreq = (1 - header['baryv']) * chanfreq
    return chanfreq


def bitrev(inval, nbits):
    r"""
    This function bit-reverses the given value "inval" with the number of bits, "nbits".

    Parameters
    ----------
    inval : int
      Number to be bit-reversed.
    nbits : int
      The length of inval in bits. If user only wants the bit-reverse of a certain amount of bits of
      inval, nbits is the amount of bits to be reversed counting from the least significant (rightmost)
      bit. Any bits beyond this length will not be reversed and will be truncated from the result.

    Returns
    -------
    : int
      The bit-reverse of inval. If there are more significant bits beyond nbits, they are truncated.

    References
    ----------
    - R. Ramachandran, 10-Nov-97, nfra. -- Original C implementation.
    - H. Chen, 2014 -- Python version.
    - R. Elkins (texadactyl), 2020 -- Speedup.

    """
    if nbits <= 1:
        ibitr = inval
    else:
        ifact = 2**(nbits - 1)
        k = inval
        ibitr = 0 if (1 & k == 0) else ifact
        for _ in range(2, nbits+1):
            k = k >> 1
            ifact = ifact >> 1
            if 1 & k:
                ibitr += ifact
    return ibitr


def FlipX(outbuf, xdim, ydim, xp=None):
    r"""
    This function takes in an array of values and iteratively flips ydim chunks of values of length xdim.

    Parameters
    ----------
    outbuf : ndarray
      An array with shape like (int, 1)
    xdim : int
      Size of segments to be flipped.
    ydim : int
      Amount of segments of size xdim to be flipped.
    xp : Numpy or Cupy, optional
      Math module to be used. If `None`, Numpy will be used.

    Examples
    --------
    If you have an array [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] and enter it with xdim = 5 and ydim = 2, the array will be
    modified to become [5, 4, 3, 2, 1, 10, 9, 8, 7, 6]. Note that if you wish for the whole array to be modified in this
    way, xdim * ydim should equal the length of the array. If ydim * xdim is greater than the length of the array, this
    function will error.

    """
    if not xp:
        xp = np

    xp.copyto(outbuf, outbuf.reshape((ydim, xdim))[:, ::-1].ravel())


def comp_stats(np_arr, xp=None):
    """
    Compute median and stddev of floating point vector array in a fast way, discarding outliers.

    Parameters
    ----------
    np_arr : ndarray
      Floating point vector array.
    xp : Numpy or Cupy, optional
      Math module to be used. If `None`, Numpy will be used.

    Returns
    -------
    the_median, the_stddev : numpy.float32, numpy.float32
      Median and standard deviation of input array with outliers removed.

    """
    if not xp:
        xp = np

    low, median, high = xp.percentile(np_arr, [5, 50, 95])
    drop_high = np_arr[np_arr <= high]
    drop_outliers = drop_high[drop_high >= low]
    stdev = drop_outliers.std()

    return median.astype(xp.float32), stdev.astype(xp.float32)


PASSBAND_BLOCKS = 1024      # blocks per coarse channel, when it has enough fine channels
PASSBAND_MIN_WIDTH = 32     # fewest fine channels in a block
PASSBAND_MIN_BLOCKS = 4     # fewest blocks; so at least 128 fine channels are needed
PASSBAND_MIN_GAIN = 0.01    # smallest gain returned, as a fraction of the median gain
MAD_TO_SIGMA = 1.4826       # median absolute deviation to standard deviation, Gaussian noise


def passband_block_width(n_chan):
    r"""
    Width in fine channels of the blocks used by estimate_passband().

    Parameters
    ----------
    n_chan : int
      Number of fine channels in the coarse channel.

    Returns
    -------
    width : int
      n_chan // 1024, but at least 32.
    """
    return max(PASSBAND_MIN_WIDTH, int(n_chan) // PASSBAND_BLOCKS)


def estimate_passband(band, xp=None):
    r"""
    Estimate the smooth passband of one coarse channel from its time-summed spectrum.

    The channel is cut into blocks of passband_block_width() fine channels (the last block
    takes the remainder). The median of each block is taken, which a narrow signal does not
    move. Channels whose power is not finite and positive are dead: they are left out of the
    medians, and so are blocks with more dead than live channels. A running median of
    three is taken over the remaining block medians, so one odd block does not enter. The
    medians are then joined by straight lines in the logarithm. The outermost line on each
    side is continued for one block width, which reaches the end of the channel, where the
    passband is steepest; if dead blocks lie there, the gain stays constant from then on.

    Parameters
    ----------
    band : ndarray
      Time-summed spectrum of one coarse channel, one value per fine channel.
    xp : Numpy or Cupy, optional
      Math module to be used. If `None`, Numpy will be used.

    Returns
    -------
    gain : ndarray (float64) or None
      The passband divided by its own median, so that it is near 1 in mid-channel, and
      never below PASSBAND_MIN_GAIN. None if fewer than two blocks have a usable median.
    n_floor : int
      Number of fine channels whose gain was raised to PASSBAND_MIN_GAIN.
    """
    if not xp:
        xp = np

    n_chan = int(band.shape[0])
    width = passband_block_width(n_chan)
    n_blocks = n_chan // width
    if n_blocks < PASSBAND_MIN_BLOCKS:
        raise ValueError('estimate_passband: {} fine channels in the coarse channel; at least {} are needed.'
                         .format(n_chan, PASSBAND_MIN_BLOCKS * PASSBAND_MIN_WIDTH))

    centres = xp.empty(n_blocks, dtype=xp.float64)
    medians = xp.empty(n_blocks, dtype=xp.float64)
    live = xp.isfinite(band) & (band > 0)
    all_live = bool(live.all())
    for k in range(n_blocks):
        start = k * width
        stop = n_chan if k == n_blocks - 1 else start + width
        centres[k] = 0.5 * (start + stop - 1)
        medians[k] = 0
        chosen = slice(start, stop)
        if not all_live:
            chosen = start + xp.flatnonzero(live[start:stop])
            if 2 * chosen.shape[0] < stop - start:
                continue
            centres[k] = xp.median(chosen)
        medians[k] = xp.median(band[chosen])

    usable = xp.isfinite(medians) & (medians > 0)
    if int(usable.sum()) < 2:
        return None, 0
    x = centres[usable]
    y = xp.log(medians[usable])
    # A block that is half covered by something else has a median that belongs to neither side.
    # A running median of three over the usable blocks removes one such block and leaves any
    # monotonic stretch as it is. The two outermost blocks are kept as they are.
    if y.shape[0] >= 3:
        y = xp.concatenate((y[:1], xp.median(xp.stack((y[:-2], y[1:-1], y[2:])), axis=0), y[-1:]))

    chans = xp.arange(n_chan, dtype=xp.float64)
    log_gain = xp.interp(chans, x, y)
    # Beyond the outermost usable block centres, continue the outermost line, one block width at most.
    chans = xp.clip(chans, x[0] - width, x[-1] + width)
    left = chans < x[0]
    log_gain[left] = y[0] + (chans[left] - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
    right = chans > x[-1]
    log_gain[right] = y[-1] + (chans[right] - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])

    gain = xp.exp(log_gain - xp.median(log_gain))
    low = ~(gain >= PASSBAND_MIN_GAIN)  # also catches a NaN
    gain[low] = PASSBAND_MIN_GAIN

    return gain, int(low.sum())


def robust_stats(np_arr, xp=None):
    r"""
    Median and spread of the finite values of a floating point vector, the spread taken from the
    median absolute deviation: 1.4826 * MAD, which is the standard deviation for Gaussian noise.

    comp_stats() takes the standard deviation of the central 90 percent of the values. On a
    spectrum that is not flat this measures the shape of the passband; on flat Gaussian
    noise it gives 0.79 of the standard deviation.

    Parameters
    ----------
    np_arr : ndarray
      Floating point vector array.
    xp : Numpy or Cupy, optional
      Math module to be used. If `None`, Numpy will be used.

    Returns
    -------
    the_median, the_stddev : numpy.float32, numpy.float32
      If the MAD is zero (coarsely quantised data), the_stddev is the one comp_stats() gives.
      If that is zero too, it is the standard deviation of all the values, which is zero only
      if they are all equal.
    """
    if not xp:
        xp = np

    np_arr = np_arr[xp.isfinite(np_arr)]
    median = xp.median(np_arr)
    stdev = MAD_TO_SIGMA * xp.median(xp.abs(np_arr - median))
    if not stdev > 0:
        stdev = comp_stats(np_arr, xp=xp)[1]
    if not stdev > 0:
        stdev = np_arr.std()

    return xp.float32(median), xp.float32(stdev)
