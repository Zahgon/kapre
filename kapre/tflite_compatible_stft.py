"""Workarounds for missing TFLite support for rfft and stft and tf.signal.frame.

based on:
https://github.com/tensorflow/magenta/tree/master/magenta/music
as posted in https://github.com/tensorflow/tensorflow/issues/27303
and https://gist.github.com/padoremu/8288b47ce76e9530eb288d4eec2e0b4d
"""
import math

import tensorflow as tf
import numpy as np


def _rdft_matrix(dft_length):
    """Return a precalculated DFT matrix for positive frequencies only

    Args:
        dft_length (int) - DFT length

    Returns
        rdft_mat (k x n tensor) - precalculated DFT matrix rows are frequencies
            columns are samples, k dimension is dft_length // 2 +1 bins long
    """
    pass


@tf.function
def _rdft(signal, dft_length):
    """DFT for real signals.
    Calculates the onesided dft, assuming real signal implies complex conjugate symetry,
    hence only onesided DFT is returned.

    Args:
        signal (tensor) signal to transform, assumes that the last dimension is the time dimension
            signal can be framed, e.g. (1, 40, 1024) for a single batch of 40 frames of
            length 1024
        dft_length (int) - DFT length

    Returns:
        spec_real (float32 tensor) - real part of spectrogram, e.g. (1, 40, 513) for a 1024 length dft
        spec_imag (float32 tensor) - imag part of spectrogram, e.g. (1, 40, 513) for a 1024 length dft
    """
    pass


def fixed_frame(signal, frame_length, frame_step):
    """tflite-compatible tf.signal.frame for fixed-size input.

    Args:
        signal: Tensor containing signal(s).
        frame_length: Number of samples to put in each frame.
        frame_step: Sample advance between successive frames.

    Returns:
        A new tensor where the last axis (or first, if first_axis) of input
        signal has been replaced by a (num_frames, frame_length) array of individual
        frames where each frame is drawn frame_step samples after the previous one.

    Raises:
        ValueError: if signal has an undefined axis length.  This routine only
        supports framing of signals whose shape is fixed at graph-build time.
    """
    pass


def stft_tflite(signal, frame_length, frame_step, fft_length, window_fn, pad_end):
    """tflite-compatible implementation of tf.signal.stft.
    Compute the short-time Fourier transform of a 1D input while avoiding tf ops
    that are not currently supported in tflite (Rfft, Range, SplitV).
    fft_length must be fixed. A Hann window is of frame_length is always
    applied.
    Since fixed (precomputed) framing must be used, signal.shape[-1] must be a
    specific value (so "?"/None is not supported).

    Args:
        signal: 1D tensor containing the time-domain waveform to be transformed.
        frame_length: int, the number of points in each Fourier frame.
        frame_step: int, the number of samples to advance between successive frames.
        fft_length: int, the size of the Fourier transform to apply.
        window_fn: tf.signal.window, the return of backend.get_window_fn(window_name)
        pad_end: bool, if true pads the end with zeros so that signal contains
            an integer number of frames

    Returns:
        spectrogram: Two (num_frames, fft_length) tensors containing the real and
            imaginary parts of the short-time Fourier transform of the input signal.
    """
    pass


@tf.function
def continued_fraction_arctan(x, n=100, dtype=tf.float32):
    """Continued fraction Approximation to the arctan function

        Approximate solution to arctan(x), atan is not a natively supported tflite
        op (or a flex op). n is the number of iterations, the high the more accurate.
        Accuracy is poor when the argument is large.
        https://functions.wolfram.com/ElementaryFunctions/ArcTan/10/

    Args:
        x (tensor) - argument tensor to calculate arctan of
        n (int) - The number of iterations, large means arctan is more accurate
        dtype (tf.dtype) - tf.float32, or tf.float64

    Returns
        arctan(x) (tensor) - approx value of arctan(x)
    """
    pass


def atan2_tflite(y, x, n=100, dtype=tf.float32):
    """Approximation to the atan2 function

        atan is not a tflite supported op or flex op, thus this uses an Approximation
        Poor accuracy when either x is very small or y is very large.
        https://en.wikipedia.org/wiki/Atan2

    Args:
        y (tensor) - vertical component of tangent (or imaginary part of number for phase)
        x (tensor) - horizontal component of tangent (or real part of number for phase)
        n (int) - The number of iterations to use for atan approximations,
            larger means arctan is more accurate
        dtype (tf.dtype) - tf.float32, or tf.float64

    Returns
        atan2(x) (tensor) - approx value of atan2(x)
    """
    pass
