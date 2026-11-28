"""Zernike polynomials on an arbitrary unit circle (centre, radius) with Fringe or Noll ordering, and least-squares fitting.

Conventions:
    - Pixel coordinates: x = column, y = row; theta = atan2(y - cy, x - cx). This matches apre REVEAL's Zernike angles.
    - Signed m: m >= 0 -> R_n^m(rho) cos(m theta), m < 0 -> R_n^|m|(rho) sin(|m| theta).
    - Fringe ordering (University of Arizona, 1-based): Z1 piston, Z2/Z3 tilt x/y, Z4 power, Z5/Z6 astig 0/45, Z7/Z8 coma x/y, Z9 spherical, ...
    - Noll ordering (1-based): Z1 piston, Z2/Z3 tilt x/y, Z4 defocus, Z5/Z6 astig 45/0, Z7/Z8 coma y/x, Z11 spherical, ...
    - normalize=False gives unnormalised polynomials (edge value 1, the Fringe/REVEAL convention);
      normalize=True gives Noll normalisation (unit RMS over the full unit disk).
    - Masks follow numpy.ma: True = pixel excluded.
    - Fringe indices are limited to the standard 37 terms (Z37 = (12, 0)); use Noll for higher orders.
    - The radial polynomial uses the explicit factorial sum, accurate up to n ~ 20.
"""

from collections.abc import Iterable
from math import factorial

import numpy as np
from numpy.typing import NDArray
from skimage.restoration import unwrap_phase

Terms = int | Iterable[int]


FRINGE_MAX = 37


def fringe_to_nm(j: int) -> tuple[int, int]:
    """Fringe index (1-based, 1..37) -> (n, signed m).

    The standard Fringe set has 37 terms: Z1..Z36 follow the group pattern below and Z37 is (12, 0).
    """
    if not 1 <= j <= FRINGE_MAX:
        raise ValueError(f"Fringe index must be in 1..{FRINGE_MAX}, got {j}")
    if j == FRINGE_MAX:
        return 12, 0
    k, g = 0, 0
    while True:
        for m in range(g, -1, -1):  # group g holds (n + |m|) / 2 == g, highest |m| first
            for sign in (1, -1) if m else (1,):  # cos before sin
                k += 1
                if k == j:
                    return 2 * g - m, sign * m
        g += 1


def noll_to_nm(j: int) -> tuple[int, int]:
    """Noll index (1-based) -> (n, signed m)."""
    if j < 1:
        raise ValueError("Noll index starts at 1")
    n, j1 = 0, j - 1
    while j1 > n:
        n += 1
        j1 -= n
    m = (n % 2) + 2 * ((j1 + ((n + 1) % 2)) // 2)
    return n, (m if j % 2 == 0 else -m)


def index_to_nm(j: int, ordering: str = "fringe") -> tuple[int, int]:
    """1-based index in the given ordering ('fringe' or 'noll') -> (n, signed m)."""
    if ordering == "fringe":
        return fringe_to_nm(j)
    if ordering == "noll":
        return noll_to_nm(j)
    raise ValueError(f"unknown ordering '{ordering}' (use 'fringe' or 'noll')")


def _indices(terms: Terms) -> list[int]:
    """An int N means terms 1..N; otherwise the given 1-based indices."""
    return list(range(1, terms + 1)) if isinstance(terms, int) else list(terms)


def radial(n: int, m: int, rho: NDArray[np.float64]) -> NDArray[np.float64]:
    """Zernike radial polynomial R_n^|m|(rho)."""
    m = abs(m)
    if m > n or (n - m) % 2:
        return np.zeros_like(rho)
    out = np.zeros_like(rho)
    for k in range((n - m) // 2 + 1):
        out += (-1) ** k * factorial(n - k) / (factorial(k) * factorial((n + m) // 2 - k) * factorial((n - m) // 2 - k)) * rho ** (n - 2 * k)
    return out


def zernike(n: int, m: int, rho: NDArray[np.float64], theta: NDArray[np.float64], normalize: bool = False) -> NDArray[np.float64]:
    """Zernike polynomial Z_n^m at polar coordinates (rho on the unit circle)."""
    z = radial(n, m, rho) * (np.cos(m * theta) if m >= 0 else np.sin(-m * theta))
    return z * np.sqrt((2 if m else 1) * (n + 1)) if normalize else z


def polar_coordinates(shape: tuple[int, int], center: tuple[float, float] | None = None, radius: float | None = None) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(rho, theta) of every pixel, normalised to the unit circle at center=(x, y) [px] with radius [px].

    Defaults: center = image centre ((W - 1) / 2, (H - 1) / 2), radius = min(H, W) / 2.
    """
    h, w = shape
    cx, cy = ((w - 1) / 2, (h - 1) / 2) if center is None else center
    radius = min(h, w) / 2 if radius is None else radius
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x, y = (xx - cx) / radius, (yy - cy) / radius
    return np.hypot(x, y), np.arctan2(y, x)


def _basis(rho: NDArray[np.float64], theta: NDArray[np.float64], terms: Terms, ordering: str, normalize: bool) -> NDArray[np.float64]:
    return np.stack([zernike(*index_to_nm(j, ordering), rho, theta, normalize) for j in _indices(terms)])


def zernike_basis(shape: tuple[int, int], terms: Terms, center: tuple[float, float] | None = None, radius: float | None = None, ordering: str = "fringe", normalize: bool = False) -> NDArray[np.float64]:
    """Stack of Zernike polynomials over the whole image, shape (len(terms), H, W). Memory: 8 * len(terms) * H * W bytes."""
    rho, theta = polar_coordinates(shape, center, radius)
    return _basis(rho, theta, terms, ordering, normalize)


def _data_and_excluded(surface: NDArray, mask: NDArray[np.bool_] | None) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    data = np.ma.getdata(surface).astype(np.float64)
    excluded = np.ma.getmaskarray(surface) | ~np.isfinite(data)
    return data, (excluded | np.asarray(mask, dtype=bool)) if mask is not None else excluded


def zernike_fit(surface: NDArray, terms: Terms, center: tuple[float, float] | None = None, radius: float | None = None, mask: NDArray[np.bool_] | None = None, ordering: str = "fringe", normalize: bool = False) -> NDArray[np.float64]:
    """Least-squares Zernike coefficients of a surface (all terms fitted simultaneously).

    Examples:
        coeffs = zernike_fit(surface, 9)                                   # Fringe Z1..Z9 on the image-centred circle
        coeffs = zernike_fit(surface, [2, 3, 4], center=(468.5, 660.2), radius=497.8, mask=excluded)

    Pixels are excluded where `mask` is True, where `surface` is masked (numpy.ma) and where it is not finite.
    Coefficients are in the units of `surface`, one per term, in the order of `terms`.
    """
    data, excluded = _data_and_excluded(surface, mask)
    rho, theta = polar_coordinates(data.shape, center, radius)
    keep = ~excluded
    basis = _basis(rho[keep], theta[keep], terms, ordering, normalize)  # only the fitted pixels: (K, N)
    coeffs, *_ = np.linalg.lstsq(basis.T, data[keep], rcond=None)
    return coeffs


def zernike_surface(coeffs: NDArray[np.float64], shape: tuple[int, int], terms: Terms, center: tuple[float, float] | None = None, radius: float | None = None, ordering: str = "fringe", normalize: bool = False) -> NDArray[np.float64]:
    """Surface sum_j coeffs[j] * Z_terms[j], shape (H, W)."""
    indices = _indices(terms)
    if len(coeffs) != len(indices):
        raise ValueError(f"{len(coeffs)} coefficients for {len(indices)} terms")
    rho, theta = polar_coordinates(shape, center, radius)
    out = np.zeros(shape, dtype=np.float64)
    for c, j in zip(coeffs, indices):  # accumulate term by term instead of stacking a full basis
        out += c * zernike(*index_to_nm(j, ordering), rho, theta, normalize)
    return out


def zernike_remove(surface: NDArray, terms: Terms, center: tuple[float, float] | None = None, radius: float | None = None, mask: NDArray[np.bool_] | None = None, ordering: str = "fringe", normalize: bool = False) -> tuple[np.ma.MaskedArray, NDArray[np.float64]]:
    """Fit `terms` (see zernike_fit) and subtract them.

    Returns (residual, coeffs). The residual is masked where the fit excluded pixels; residual.data holds surface - fit at every pixel.
    """
    data, excluded = _data_and_excluded(surface, mask)
    coeffs = zernike_fit(data, terms, center, radius, excluded, ordering, normalize)
    return np.ma.masked_array(data - zernike_surface(coeffs, data.shape, terms, center, radius, ordering, normalize), mask=excluded), coeffs


def wavefront_to_phase_delay(wavefront: NDArray[np.complex64], λ: float = 632.992) -> NDArray[np.float64]:
    """
    Calculate the phase delay in nanometers from the a complex wavefront, with piston, tip, tilt and defocus removed.

    Parameters:
        wavefront: NDArray[np.complex64]
            Wavefront (numpy.ma masked array; masked pixels are ignored)
        λ: float = 632.992
            Wavelength

    Returns: NDArray[np.float64]:
        Phase delay of the wavefront
    """
    phase = unwrap_phase(np.angle(wavefront) + np.pi)
    phase_delay_nm = λ * phase / (2 * np.pi)
    residual, _ = zernike_remove(phase_delay_nm, 4)  # piston, tip, tilt, defocus about the image centre
    return residual
