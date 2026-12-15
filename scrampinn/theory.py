"""Gas-dynamics relations used for validation (calorically perfect gas)."""
import numpy as np

GAMMA = 1.4


def oblique_beta(M1, theta_deg, g=GAMMA):
    """Weak-shock angle beta [deg] from the theta-beta-M relation (bisection)."""
    th = np.radians(theta_deg)

    def f(b):
        return np.tan(th) - 2 / np.tan(b) * (M1**2 * np.sin(b)**2 - 1) / (M1**2 * (g + np.cos(2 * b)) + 2)

    lo, hi = np.arcsin(1 / M1) + 1e-9, np.radians(64.0)   # weak branch lies below ~64 deg for M>2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return np.degrees(0.5 * (lo + hi))


def oblique_jump(M1, theta_deg, g=GAMMA):
    """Return beta [deg], p2/p1, rho2/rho1, T2/T1, M2 across a weak oblique shock."""
    b = np.radians(oblique_beta(M1, theta_deg, g))
    th = np.radians(theta_deg)
    Mn1 = M1 * np.sin(b)
    p = 1 + 2 * g / (g + 1) * (Mn1**2 - 1)
    r = (g + 1) * Mn1**2 / ((g - 1) * Mn1**2 + 2)
    Mn2 = np.sqrt((1 + 0.5 * (g - 1) * Mn1**2) / (g * Mn1**2 - 0.5 * (g - 1)))
    M2 = Mn2 / np.sin(b - th)
    return np.degrees(b), p, r, p / r, M2


def normal_jump(M1, g=GAMMA):
    p = 1 + 2 * g / (g + 1) * (M1**2 - 1)
    M2 = np.sqrt((1 + 0.5 * (g - 1) * M1**2) / (g * M1**2 - 0.5 * (g - 1)))
    return p, M2
