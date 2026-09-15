import numpy as np
import skimage, scipy
import logging

from collections.abc import Iterable
from .. import utils
from ..utils import Param
from . import pfield


_EPS = np.finfo(np.float32).eps
mysinc = lambda x = None: np.sin(np.abs(x) + _EPS)/ (np.abs(x) + _EPS) # [NOTE: In MATLAB/numpy, sinc is sin(pi*x)/(pi*x)]


def get_signed_distance(field: np.ndarray, xbound_range: np.ndarray, 
                        ybound_range: np.ndarray, zbound_range, scatter_coords) -> np.ndarray:
    """
    Compute the signed distance function, using the gradient of a complex field
    """
    grad_phase_unwrapped = np.gradient(field) # TODO: this might not work if 3D
    grad_phase_unwrapped_normalized = grad_phase_unwrapped / np.linalg.norm(grad_phase_unwrapped, axis=0)

    # Grad at scatter TODO: this can be much faster without the loops, by vectorisation
    distanceFromClosestGridPoint = np.zeros(scatter_coords.shape[0])
    for i, coord in enumerate(scatter_coords):
        # Obtain the coordinates of the closest grid point
        if ybound_range is not None:
            closest_grid_point = np.array( [np.argmin(np.abs(xbound_range - coord[0])),
                                           np.argmin(np.abs(ybound_range - coord[1])),
                                           np.argmin(np.abs(zbound_range - coord[2]))]
                                           )
            displacementFromClosestGridPoint = np.array([xbound_range[closest_grid_point[0]] - coord[0],
                                                        ybound_range[closest_grid_point[1]] - coord[1],
                                                        zbound_range[closest_grid_point[2]] - coord[2]])
        else:
            closest_grid_point = np.array([np.argmin(np.abs(xbound_range - coord[0])),
                                           np.argmin(np.abs(zbound_range - coord[1]))])
            displacementFromClosestGridPoint = np.array([xbound_range[closest_grid_point[0]] - coord[0],
                                                        zbound_range[closest_grid_point[1]] - coord[1]])
        # Get the gradient
        grad = grad_phase_unwrapped_normalized[:, *closest_grid_point]
        distanceFromClosestGridPoint[i] = np.dot(grad, displacementFromClosestGridPoint)
    return distanceFromClosestGridPoint


def simus(bounds: np.ndarray, delaysTX: np.ndarray,
        RC: np.ndarray, scatter_coords: np.ndarray, 
        param: utils.Param, options: utils.Options = None,
        useDoublePrecision = True,  is3D = False, 
        P_SPECT_grid: np.ndarray = None, f = None, IDX2 = None, 
        computeDistanceGradientsEveryKIterations = 50, extraOutputDict = {}, phase_correction = False) -> tuple[np.ndarray, np.ndarray] : 
    """
    Does the simus using interpolation, for the harmonic.
    P_SPECT_grid, f, and IDX2 needs to be either fully or not, if you want to reuse the result of a previous pressure field.
    TODO: Add docstring for simus function.
    TODO: use automatic bounds detection if bounds is None. IDEA: Try a coarse grid using linear pfield.
    """
    logging.debug("Starting simus harmonic")
    # Arguments cleaning and validation
    if not all([P_SPECT_grid is None, f is None, IDX2 is None]) and not any([P_SPECT_grid is not None, f is not None, IDX2 is not None]):
        raise ValueError("P_SPECT_grid, f, and IDX2 must be either all None, or all given.")

    if not is3D:
        if len(bounds) == 3:
            raise ValueError("Found 3 bounds for a 2D simulation. Is this an error?")
        xbound = bounds[0]
        zbound = bounds[1]
    else:
        xbound = bounds[0]
        ybound = bounds[1]
        zbound = bounds[2]

    if P_SPECT_grid is None:
        if options is None:
          options = utils.Options()
          options.FrequencyStep = 1/4 # Make more frequency bins, as in simus

        P_1, P_SPECT_grid, IDX2, f = pfield(bounds, delaysTX, param, options, is3D = is3D)


    logging.debug("Finished computing harmonic pressure field")

    extraOutputDict['IDX2'] = IDX2
    extraOutputDict['f'] = f
    extraOutputDict['P_SPECT_grid'] = P_SPECT_grid
    extraOutputDict['xbound'] = xbound
    extraOutputDict['zbound'] = zbound
    extraOutputDict['x'] = np.linspace(xbound[0], xbound[-1], num=P_SPECT_grid.shape[0])
    extraOutputDict['z'] = np.linspace(zbound[0], zbound[-1], num=P_SPECT_grid.shape[-2])


    xbound_range = np.linspace(xbound[0], xbound[-1], num=P_SPECT_grid.shape[-2])
    zbound_range = np.linspace(zbound[0], zbound[-1], num=P_SPECT_grid.shape[0])
    if is3D:
        ybound_range = np.linspace(ybound[0], ybound[-1], num=P_SPECT_grid.shape[1])
        ranges = (zbound_range, ybound_range, xbound_range)
    else:
        ranges = (zbound_range, xbound_range)

    # Convert to numpy if not already
    if not isinstance(scatter_coords, np.ndarray):
        scatter_coords = np.array(scatter_coords, dtype=np.float64)
    if not isinstance(delaysTX, np.ndarray):
        delaysTX = np.array(delaysTX, dtype=np.float64)
    if not isinstance(RC, np.ndarray):
        RC = np.array(RC, dtype=np.float64)
    assert scatter_coords.ndim == 2, "scatter_coords must be a 2D array."
    RC = RC.reshape(-1, 1)
    assert RC.shape[0] == scatter_coords.shape[0], "RC must have the same number of elements as scatter_coords."

    # --- Compute Geometry and Propagation ---
    xs = scatter_coords[:, 0]
    zs = scatter_coords[:,-1]
    scatter_coords_interpolation = scatter_coords[:, ::-1]

    # Get transducer element positions (xe, ze) and orientations (THe)
    xe, ze, THe, _ = param.getElementPositions() # Shapes (Nelements,)

    # Calculate distances and angles between scatterers and elements
    # Reshape xs, zs for broadcasting: (n_scatterers, 1) vs (1, Nelements)
    dxi = xs[:, np.newaxis] - xe[np.newaxis, :] # Shape (n_scatterers, Nelements)
    dzi = zs[:, np.newaxis] - ze[np.newaxis, :] # Shape (n_scatterers, Nelements)
    r2 = dxi**2 + dzi**2
    if is3D:
        dyi = scatter_coords[:, 1][:, np.newaxis] - ye[np.newaxis, :]
        r2 += dyi**2
    r = np.sqrt(r2).astype(np.float64) # Shape (n_scatterers, Nelements)

    # Angle relative to element normal (accounts for element orientation THe)
    angles_rel_z = np.arcsin(np.clip(dxi / (r + _EPS), -1.0, 1.0))
    Th = angles_rel_z - THe[np.newaxis, :] # Shape (n_scatterers, Nelements)
    sinTh = np.sin(Th)

    probeFunction = param.getProbeFunction()
    alpha_dB = param.attenuation

    k_reduced = 0
    dtype_complex = np.complex128 if useDoublePrecision else np.complex64
    dtype_real = np.float64 if useDoublePrecision else np.float32
    RF_SPECT = np.zeros((len(f), delaysTX.size), dtype=dtype_complex)

    distanceFromClosestGridPoint = None
    distanceFromClosestGridPointComputedAtFreqK = -10000

    logging.debug(f"Sizes: nScatterers {scatter_coords.shape[0]}, nFreqs {len(f)}, P_SPECT_grid {P_SPECT_grid.shape}, IDX2 {IDX2.sum()}")
    dw = 2* np.pi *(f[1] - f[0])
    dkw = dw/param.c
    dkwa  = (alpha_dB / 8.69) * (dw / 1e6/ 2 /np.pi) * 1e2
    D_EXP = np.exp(-dkwa * r + 1j * np.mod(dkw * r, 2 * np.pi)).astype(dtype_complex)
    EXP = None


    for k, w in enumerate(2*np.pi*f):
        if not IDX2[k]:
            continue
        
        # If the frequency is too far, recompute it
        if phase_correction and np.abs(distanceFromClosestGridPointComputedAtFreqK - k_reduced)  >  computeDistanceGradientsEveryKIterations/2:
            if k_reduced + computeDistanceGradientsEveryKIterations/2  < P_SPECT_grid.shape[-1]:
                distanceFromClosestGridPointComputedAtFreqK = k_reduced + computeDistanceGradientsEveryKIterations//2
            else:
                distanceFromClosestGridPointComputedAtFreqK = (k_reduced + P_SPECT_grid.shape[-1])//2

            # TODO: unwrap_phase is very slow
            angle = skimage.restoration.unwrap_phase(np.angle(P_SPECT_grid[..., distanceFromClosestGridPointComputedAtFreqK])).T
            distanceFromClosestGridPoint = get_signed_distance(angle, 
                                                               xbound_range, None if not is3D else ybound_range,
                                                               zbound_range, scatter_coords)

        # STEP 1: Interpolate the field at the scatter coordinate
        # Interpolate the magnitude TODO: check why reversed
        norm_interpolator = scipy.interpolate.RegularGridInterpolator(ranges, np.abs(P_SPECT_grid[..., k_reduced]).astype(dtype_real), method='linear', bounds_error=False, fill_value=0)
        norm_interpolated = norm_interpolator(scatter_coords_interpolation)
        # Interpolate the phase
        phase_interpolator = scipy.interpolate.RegularGridInterpolator(ranges, np.angle(P_SPECT_grid[..., k_reduced]).astype(dtype_real),  method='nearest', bounds_error=False, fill_value=0)
        phase_interpolated = phase_interpolator(scatter_coords_interpolation)
          # Phase interpolation: Correct with the signed propagation distance from the closest grid point
        if phase_correction:
            phase_interpolated += distanceFromClosestGridPoint * w / param.c


        P_SPECT_interp = norm_interpolated * np.exp(1j * phase_interpolated) # Slow as hell... maybe something faster
        k_reduced += 1

        # STEP 2: Compute the backpropagation matrix
        # If the frequency is not included, ignore it ...
        kw = w / param.c # wavenumber for the current frequency.
        kwa = (alpha_dB / 8.69) * (w / 1e6/ 2 /np.pi) * 1e2 #  attenuation-based wavenumber

        # Compute the Green's function propagation factor:
        # TODO: use fast evaluation as in normal simus (pfield)
        if not is3D:
            if EXP is None:
                EXP = np.exp(-kwa * r + 1j * np.mod(kw * r, 2 * np.pi)).astype(dtype_complex) / np.sqrt(r)
            else:
                EXP *= D_EXP
        else:
            if EXP is None:
                EXP = np.exp(-kwa * r + 1j * np.mod(kw * r, 2 * np.pi)).astype(dtype_complex) / (4 * np.pi * r)
            else:
                EXP *= D_EXP

        # Directivity
        DIR_argument = kw * param.width / 2 * sinTh
        DIR = mysinc(DIR_argument)

        # Propagation
        propagation = (EXP * DIR).reshape(RC.shape[0], param.Nelements) # Shape: (n_scatterers, Nelements)

        # STEP 3: Compute and accumulate
        probe_resp = probeFunction(w - 2 * np.pi*param.fc) # For harmonic, filter around 2 times the fc
        #print(probe_resp)
        RF_SPECT[k, :] = probe_resp * ((RC.flatten() * P_SPECT_interp.flatten()).reshape(1, -1) @ propagation) # TODO: need to be filtered back by the probe function

    # Now, we need to compute the rfftt
    param.fs = 8 * param.fc # GB: not sure 

    nf = int(np.ceil(param.fs/(f[1] - f[0])))
    RF = np.fft.irfft(np.conj(RF_SPECT), n=nf, axis=0)
    RF = RF[: (nf + 1) // 2] # Take only the first half of the RF signal
    return RF, RF_SPECT
