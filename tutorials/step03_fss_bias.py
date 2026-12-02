"""
Step 3: displacement vs. bias.

So far the forecast always had the right SIZE, only the wrong PLACE.
Now we also let the forecast over- or under-predict the burned area (bias)
and see how the FSS curve behaves differently.

Cases (observation is always a 10x10 square, 100 px):
  - perfect          : same square, same place
  - shift only       : 10x10, shifted 8 px
  - over-forecast    : 14x14 (196 px), same centre  -> ~2x too much fire
  - under-forecast   : 6x6   (36 px),  same centre  -> ~3x too little fire
  - over + shift     : 14x14, shifted 8 px

Requirements: numpy scipy matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter

N = 100                                  # bigger domain so curves have room
WINDOWS = list(range(1, 2 * N, 4))       # up to 2N-1: window covers the whole domain


def fss(obs, fcst, n):
    """Fractions Skill Score for two binary fields and an n x n window."""
    P_o = uniform_filter(obs, size=n, mode="constant")
    P_f = uniform_filter(fcst, size=n, mode="constant")
    mse = np.mean((P_f - P_o) ** 2)
    mse_ref = np.mean(P_f ** 2) + np.mean(P_o ** 2)
    if mse_ref == 0:
        return np.nan
    return 1 - mse / mse_ref


def square(size, centre=(50, 50), shift=0):
    """Binary field with a size x size square, optionally shifted to the right."""
    field = np.zeros((N, N))
    r0 = centre[0] - size // 2
    c0 = centre[1] - size // 2 + shift
    field[r0:r0 + size, c0:c0 + size] = 1
    return field


obs = square(10)
cases = {
    "perfect":        square(10),
    "shift 8 px":     square(10, shift=8),
    "over (14x14)":   square(14),
    "under (6x6)":    square(6),
    "over + shift 8": square(14, shift=8),
}

f_o = obs.mean()
fig, ax = plt.subplots(figsize=(9, 5))
for label, fcst in cases.items():
    scores = [fss(obs, fcst, n) for n in WINDOWS]
    line, = ax.plot(WINDOWS, scores, marker="o", ms=3, label=label)

    # Theoretical ceiling when the window covers everything:
    # both fraction maps become flat at their overall frequencies f_f and f_o,
    # so FSS -> 2 f_f f_o / (f_f^2 + f_o^2). It equals 1 only if f_f == f_o.
    f_f = fcst.mean()
    ceiling = 2 * f_f * f_o / (f_f ** 2 + f_o ** 2)
    ax.axhline(ceiling, color=line.get_color(), ls=":", lw=1)
    print(f"{label:<15} forecast area = {int(fcst.sum()):>3} px "
          f"(obs 100)  -> ceiling = {ceiling:.3f}, FSS at n=1: {scores[0]:.3f}")

ax.set_xlabel("Window size n (pixels)")
ax.set_ylabel("FSS")
ax.set_ylim(0, 1.02)
ax.set_title("Displacement vs. bias (dotted lines = large-scale ceiling)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()