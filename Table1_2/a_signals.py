import numpy as np
jnp = np
from scipy.special import sph_harm_y

def make_signal_1():
    f_truth = lambda x: 2 * np.tanh(x[:, 0]) + 1 * np.cos(10 * x[:, 1]) + 2 * x[:, 2]
    return f_truth

def make_signal_2():
    n1 = np.array([0.0, 0.0, 1.0])
    n2 = np.array([0.0, 1.0, 0.0])

    def rotate(v, k, a):
        k = k / np.linalg.norm(k)
        return v * np.cos(a) + np.cross(k, v) * np.sin(a) + k * np.dot(k, v) * (1 - np.cos(a))
    n3 = rotate(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 1.0]), np.deg2rad(35.0))
    sig_narrow = 0.25
    sig_wide = 0.75
    halo_w = 1.5
    f_truth = lambda x: np.exp(-(x @ n1) ** 2 / sig_narrow ** 2) + halo_w * np.exp(-(x @ n1) ** 2 / sig_wide ** 2) + np.exp(-(x @ n2) ** 2 / sig_narrow ** 2) + halo_w * np.exp(-(x @ n2) ** 2 / sig_wide ** 2) + np.exp(-(x @ n3) ** 2 / sig_narrow ** 2) + halo_w * np.exp(-(x @ n3) ** 2 / sig_wide ** 2)
    return f_truth

def car_to_sph(car):
    x, y, z = (car[..., 0], car[..., 1], car[..., 2])
    colat = jnp.arccos(z)
    lon = jnp.arctan2(y, x)
    lon = (lon + 2 * jnp.pi) % (2 * jnp.pi)
    return jnp.stack([colat, lon], axis=-1)

def rotate(sph, roll):
    """
    Apply a roll rotation to the points in spherical coordinates (colatitude, longitude) in [0, pi] x [0, 2pi].
    
    Parameters:
    colatitude (float or jnp.ndarray): Colatitude values in the range [0, pi].
    longitude (float or jnp.ndarray): Longitude values in the range [0, 2pi].
    angle (float): Angle of rotation in radians.
    
    Returns:
    jnp.ndarray: Array of transformed colatitude and longitude values.
    """
    colatitude, longitude = (sph[..., 0], sph[..., 1])
    x = jnp.sin(colatitude) * jnp.cos(longitude)
    y = jnp.sin(colatitude) * jnp.sin(longitude)
    z = jnp.cos(colatitude)
    new_x = x
    new_y = jnp.cos(roll) * y - jnp.sin(roll) * z
    new_z = jnp.sin(roll) * y + jnp.cos(roll) * z
    new_colatitude = jnp.arccos(new_z / jnp.sqrt(new_x ** 2 + new_y ** 2 + new_z ** 2))
    new_longitude = jnp.arctan2(new_y, new_x)
    return jnp.stack([new_colatitude, new_longitude], axis=-1)

def reversed_spherical_harmonic(sph, m, n):
    colat, lon = (sph[..., 0], sph[..., 1])
    return jnp.asarray(sph_harm_y(n, m, np.asarray(lon), np.asarray(colat)).real)

def target_f(sph):
    return reversed_spherical_harmonic(sph, m=1, n=2) + reversed_spherical_harmonic(rotate(sph, roll=jnp.pi / 2), m=1, n=1)
