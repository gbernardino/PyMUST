"""
This module computes the harmonic (non-linear) field
"""
from collections.abc import Iterable

import numpy as np
import scipy

from .. import utils
from .. import pfield as linear_pfield
from .. import pfield3
# 

import logging

def compute_convolution_green_function(k, P1_SPECT, P02_SPECT_compact, fs, pixel_size, D_kernel, is3D, param, dtype_complex):

    D_kernel_effective = D_kernel

    w = 2* np.pi * fs[k]
    k_wave = w / param.c
    # Compute the Green's function
    if not is3D:
        N, M = D_kernel_effective.shape
        G = np.zeros((N, M), dtype=dtype_complex)
        N_2 = (N+1)//2
        M_2 = (M+1)//2
        is_odd_N = N % 2
        is_odd_M = M % 2
        # TODO: can still reduce to half of it, since the upper and lower diagonals are the same
        kD_first_quarter = k_wave * D_kernel_effective[:N_2, :M_2]
        far_field = kD_first_quarter > 100  # Approximate maximal erorr of 0.1%
        near_field = np.logical_not(far_field)
        kD_far_field = kD_first_quarter[far_field]
        kD_near_field = kD_first_quarter[near_field]

        G[:N_2, :M_2][near_field] = (1j / 4 * scipy.special.hankel1(0, kD_near_field)).astype(dtype_complex)
        G[:N_2, :M_2][far_field] = (1j / 4 * np.exp(1j * (kD_far_field - np.pi/4) ) * (np.sqrt((2/np.pi /kD_far_field)))).astype(dtype_complex)

        # For far field, use the exponential approximation
        # G = np.exp(1j * k_wave * r) / (4 * np.pi * r)

        G[:N_2, M_2:] =  G[:N_2, :M_2 -is_odd_M][:, ::-1]
        G[N_2: :] = G[:N_2 -is_odd_N, : ][::-1, :]
    else:
        G  =  np.exp(1j * k_wave * D_kernel_effective) / (4 * np.pi * D_kernel_effective) # 3D Green's function
    G *= pixel_size
    kwa = param.attenuation / 8.69 * (w / (2 * np.pi)) / 1e6 * 1e2
    # Apply attenuation
    G *= np.exp(-kwa * D_kernel_effective)

    # Convolve
    P1_conv = scipy.signal.fftconvolve(P02_SPECT_compact[...,k],G, mode='same')  #GB: Important, you don't  need to make the P02 smaller, but G!

    # Multiply by a frequency-dependent factor and scale by grid spacing.
    P1_SPECT[...,k] = (w / 2) ** 2 * P1_conv #  *dz if 3D ; Important, you don't  need to make the P02 smaller, but G!




def pfield(bounds: np.ndarray, delaysTX: np.ndarray,
        param: utils.Param, options: utils.Options = None, 
        doublePrecision: bool = False, debug: bool = False,
        reducedKernel: bool = False, DR: int = 30,
        auxiliary_returns: Iterable[str] = None, is3D = False):
    """
    Initial implementation of the harmonic (non-linear) field.
    """
    if not is3D:
        if len(bounds) == 3:
            raise ValueError("Found 3 bounds for a 2D simulation. Is this an error?")
        xbound = bounds[0]
        zbound = bounds[1]
    else:
        xbound = bounds[0]
        ybound = bounds[1]
        zbound = bounds[2]
    logging.debug(f"Bounds: {xbound}, {zbound}")
    # Ensure auxiliary_returns is a set of str
    if isinstance(auxiliary_returns, str):
        auxiliary_returns = {auxiliary_returns}
    elif isinstance(auxiliary_returns, Iterable):
        auxiliary_returns = {item for item in auxiliary_returns if isinstance(item, str)}
    else:
        auxiliary_returns = set()

    # Assert that reducedKernel is a bool
    assert isinstance(reducedKernel, bool), "reducedKernel must be a boolean."
    if reducedKernel:
        assert utils.isnumeric(DR) and DR > 0, "DR must be a positive integer."
    # Assert that doublePrecision is a bool
    assert isinstance(doublePrecision, bool), "doublePrecision must be a boolean."
    # Define complex number type based on doublePrecision
    dtype_complex = np.complex128 if doublePrecision else np.complex64

    c = param.c
    lambda_ = param.c / param.fc
    logging.debug("Starting to compute P0")
    if not is3D:
        _, _, IDX = linear_pfield(np.array([1e-6]), None,  np.array([1e-6]), delaysTX, param, options = options)
        fs = param.f[IDX]
    else:
        _, _, IDX = pfield3(np.array([1e-6]).reshape(1,1,1), 
                            np.array([1e-6]).reshape(1,1,1),
                            np.array([1e-6]).reshape(1,1,1),
                            delaysTX, param, options=options)
        fs = param.f[IDX]
    logging.debug("Finished computing P0")

    #
    #if not isinstance(xbound, np.ndarray):
    #    xbound = np.array([-4e-2,4e-2]) # in m
    #if not isinstance(zbound, np.ndarray):
    #    zbound = np.array([lambda_/2,10e-2]) # in m
    if zbound[0] < lambda_/2:
        zbound[0] = lambda_/2

    Nx = np.ceil(2*range_matlab(xbound)/min(c/fs))
    Nz = np.ceil(2*range_matlab(zbound)/min(c/fs))

    gridScalingFactor =  options.get('gridScalingFactor', 1)
    Nx *= gridScalingFactor
    Nz *= gridScalingFactor

    Nx = round(Nx / 2) * 2 + 1
    Nz = round(Nz / 2) * 2 + 1
    print(Nx, Nz)

    if is3D:
        Ny = np.ceil(2*range_matlab(ybound)/min(c/fs))
        Ny = round(Ny / 2) * 2 + 1

    logging.debug(f"DEBUG - Number of grid points in x: {Nx}, in z: {Nz}" + ' ' + (f"in y: {Ny}" if is3D else ""))

    # TODO precompute the needed RAM and check if it is too large

    # Save the number of grid points in the param structure
    param.Nx = int(Nx)
    param.Nz = int(Nz)
    param.xbound = xbound
    param.zbound = zbound
    if is3D:
        param.Ny = int(Ny)
        param.ybound = ybound

    x = np.linspace(min(xbound),max(xbound),Nx)
    z = np.linspace(min(zbound),max(zbound),Nz)
    dx = np.mean(np.diff(x)) # grid spacing in x (m)
    dz = np.mean(np.diff(z)) # grid spacing in z (m)
    if is3D:
        y = np.linspace(min(ybound),max(ybound),Ny)
        dy = np.mean(np.diff(y))
        X, Y, Z = np.meshgrid(x, y, z)
        if options is None:
            options = utils.Options()
        # Do it  by slices, to avoid memory issues
        if  Ny > 32:
            for k, _ in enumerate(y):
                if k != 0:
                    options.f = f.copy()
                P0_i, P0_SPECT_i, linear_IDX = pfield3(X[:, [k], :],Y[:, [k], :], Z[:, [k], :],delaysTX,param,options=options if options else None)
                if k == 0:
                    P0 = np.zeros((len(x), len(y), len(z)), dtype=dtype_complex)
                    P0_SPECT = np.zeros((len(x), len(y), len(z), len(param.f[linear_IDX])), dtype=dtype_complex)
                    f = param.f.copy()
                P0[:, k, :] = P0_i[:, 0, :]
                P0_SPECT[:,k, :, :] = P0_SPECT_i[:, 0, :, :]
        else:
            P0, P0_SPECT, linear_IDX = pfield3(X, Y, Z, delaysTX, param, options=options if options else None)

    else:
        X, Z = np.meshgrid(x, z)
        P0, P0_SPECT, linear_IDX = linear_pfield(X,None, Z,delaysTX,param,options=options if options else None)
    if "P0" not in auxiliary_returns: del P0  # Free memory if not needed

    logging.debug ("DEBUG - Finished computing P0")


    # Adjust complex precision using dtype_complex
    P0_SPECT = P0_SPECT.astype(dtype_complex)
    
    
    P0_SPECT /= np.max(np.abs(P0_SPECT))  # Normalize the spectrum to avoid overflow!! Warning.

    IDX = np.concatenate((linear_IDX, np.zeros_like(linear_IDX))) # Extend the IDX to match the full spectrum - also negative frequencies
    f = np.concatenate((param.f, param.f + param.f[-1] + param.f[1] - param.f[0]))
    if "linear_IDX" not in auxiliary_returns: del linear_IDX  # Free memory if not needed

    P02_SPECT_compact = scipy.signal.fftconvolve(P0_SPECT,P0_SPECT, 'full', axes = -1) # Convolve to obtain P0^2
    if "P0_SPECT" not in auxiliary_returns: del P0_SPECT  # Free memory if not needed

    # Do a simulated convolution, with the indexes (and full spectra, also the negative, to obtain where are the active frequencies after convolution)
    IDX_extended= np.concatenate((np.zeros_like(IDX), IDX))
    IDX2 = scipy.signal.convolve(IDX_extended,IDX_extended, 'same')[-len(IDX):] > 0 #Indices where the convolution is non-zero
    fs = f[IDX2]
    if "IDX_extended" not in auxiliary_returns: del IDX_extended  # Free memory if not needed

    # Filter the spectrum  - I do this before receive, so I can decide which "source" points I want to keep
    # This was important because in the previous version, I was doing the convolution of the full spectra, hence there were low frequencies generated that would be filtered out later.
    ws_P02 = 2* np.pi * fs


    if is3D:
        D_kernel = np.sqrt((X-X.mean() + dx/2)**2 + (Y-Y.mean() + dy/2)**2 + (Z-Z.mean() + dz/2)**2)
    else:
        D_kernel = np.sqrt((X-X.mean() + dx/2)**2 + (Z-Z.mean() + dz/2)**2)
    # If 3D
    # D_kernel += np.sqrt(D_kernel**2 + (Y-Y.mean() + dy/2)**2) # 3D distance kernel
    P1_SPECT = np.zeros_like(P02_SPECT_compact, dtype=dtype_complex)

    logging.debug(f"DEBUG - Number of frequencies after filtering: {len(fs)}")

    pixel_size = dx * dz
    if is3D:
        pixel_size *= dy


    for k, w  in enumerate(ws_P02): # NOTE Could be parallelized
        logging.debug (f"New iteration {k}/{len(ws_P02)}, angular freq = {w}")
        compute_convolution_green_function(k, P1_SPECT, P02_SPECT_compact, fs, pixel_size, D_kernel, is3D, param, dtype_complex)

    P1 = np.linalg.norm(P1_SPECT, axis = -1)

    if is3D:
        # If 3D, we need to compute the norm across the last three axes
        norm = np.linalg.norm(P1_SPECT.reshape((-1, P1_SPECT.shape[-1])), axis = 0)
    else:
        norm = np.linalg.norm(P1_SPECT, axis = (0, 1))

    # Filter to the frequencies that are almost -zero
    norm_db = to_decibel(norm)
    filtered_freqs = norm_db > -60
    IDX2[IDX2] = filtered_freqs
    P1_SPECT = P1_SPECT[...,filtered_freqs]

    if not auxiliary_returns:
        return P1, P1_SPECT, IDX2, f

    extra_returns = {}
    for item in auxiliary_returns:
        if item in locals():
            extra_returns[item] = locals()[item]
    return P1, P1_SPECT, IDX2, f, extra_returns

def range_matlab(x):
    """Calculate the range (difference) between the maximum and minimum of an array."""
    return max(x) - min(x)

def to_decibel(x):
    """Convert linear scale to decibel scale."""
    x = np.asarray(x)
    eps = np.finfo(x.dtype).eps
    return 20*np.log10(np.abs(x)/(np.max(np.abs(x)) + eps) + eps)

def reduceSizeKernel(kernel, nPointsKeep = 50):
    """
    Make the kernel smaller, by keeping only the central part.
    """
    if kernel.shape[0] <= nPointsKeep:
        return kernel, (0, kernel.shape[0]), (0, kernel.shape[1])
    else:
        mid_x = kernel.shape[0]//2
        mid_y = kernel.shape[1]//2
        xbound = (int(mid_x - nPointsKeep//2), int(mid_x + nPointsKeep//2))
        ybound = (int(mid_y - nPointsKeep//2), int(mid_y + nPointsKeep//2))
        return kernel[xbound[0]:xbound[1], ybound[0]:ybound[1]], xbound, ybound


def getAutomaticBounds2D(param, txdel, dbThresh = -10, n_pixels_boundary= 5,  growthFactor = 1.5, dbThreshPfield= -2 ):
    """
    Automatically obtain the x and z bounds for a pfield 
    """
    dx = param.c / param.fc * 10 # Pixel spacing of ~10 waves. TODO: make sure it is a good assumption

    options = pymust.utils.Options()
    options.dBThresh = -dbThreshPfield
    widthTransducer = param.pitch * param.Nelements


    x_range = growthFactor * np.array([-widthTransducer/2, widthTransducer/2])
    z_range = growFactor * np.array([0, widthTransducer])
    change = True

    while change:
        change = False
        # GB TODO: no need to have a rectangular grid for getting the bounds... 
        Nx = int(np.ceil(np.diff(x_range)[0] / dx))
        Nz = int(np.ceil(np.diff(z_range)[0] / dx))
        x = np.linspace(x_range[0], x_range[1], Nx)
        z = np.linspace(z_range[0], z_range[1], Nz)
        X, Z = np.meshgrid(x, z)
        P1, _, _ = pymust.pfield(X, None, Z, txdel, param, options = options)
        P1_db = to_decibel(P1)
        P1_db_th_z, P1_db_th_x = np.where(P1_db > dbThresh)

        # Check if they are near the boundary
        if np.any(P1_db_th_x < n_pixels_boundary) and  not np.isclose(x_range[0], 0):
            x_range[0] *= growthFactor
            change = True
        if np.any(P1_db_th_x > Nx - n_pixels_boundary) and  not np.isclose(x_range[1], 0):
            x_range[1] *= growthFactor
            change = True
        if np.any(P1_db_th_z < n_pixels_boundary) and  not np.isclose(z_range[0], 0):
            z_range[0] *= growthFactor
            change = True
        if np.any(P1_db_th_z > Nz - n_pixels_boundary) and  not np.isclose(z_range[1], 0):
            z_range[1] *= growthFactor
            change = True

    # Last check
    z_range= np.array([z[np.min(P1_db_th_z)] -n_pixels_boundary*dx, z[np.max(P1_db_th_z)] + n_pixels_boundary * dx])
    x_range= np.array([x[np.min(P1_db_th_x)] -n_pixels_boundary*dx, x[np.max(P1_db_th_x)] + n_pixels_boundary * dx])

    return x_range, z_range