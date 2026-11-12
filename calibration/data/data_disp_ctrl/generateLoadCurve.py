import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import savgol_filter

plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['text.usetex'] = False
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['mathtext.fontset'] = 'dejavusans'


def writeLoadCurve(fname: str, data: np.ndarray) -> None:
    with open(f"data/{fname.replace('.csv', '_load_curve.xml')}", "w") as f:
        f.write(f"<loadcurve id=\"{fname}\">\n")
        for time, load in data:
            f.write(f"<pt>{time:.4f},{load:.4f}</pt>\n")
        f.write("</loadcurve>\n")


# %% CASE: Biaxial
fname = "biax_rad.csv"
data = np.loadtxt(f"data/{fname}", delimiter=",")
stretch = data[:, 0] - 1
t = np.linspace(0, 1, len(stretch))
load_curve = stretch / stretch.max()
plt.plot(t, load_curve, label=f"{fname} (normalized)")

# smooth out stertch curve using Savitzky-Golay filter
smoothed_load_curve = np.asarray(savgol_filter(load_curve, window_length=11, polyorder=3))
smoothed_load_curve[0] = 0
smoothed_load_curve[-1] = 1
plt.plot(t, smoothed_load_curve, label=f"{fname} (smoothed)")
load_curve_arr = np.c_[t, smoothed_load_curve]
writeLoadCurve(fname, load_curve_arr)


fname = "biax_circ.csv"
data = np.loadtxt(f"data/{fname}", delimiter=",")
stretch = data[:, 0] - 1
t = np.linspace(0, 1, len(stretch))
load_curve = stretch / stretch.max()
plt.plot(t, load_curve, label=f"{fname} (normalized)")

# smooth out stertch curve using Savitzky-Golay filter
smoothed_load_curve = np.asarray(savgol_filter(load_curve, window_length=11, polyorder=3))
smoothed_load_curve[0] = 0
smoothed_load_curve[-1] = 1
plt.plot(t, smoothed_load_curve, label=f"{fname} (smoothed)")
load_curve_arr = np.c_[t, smoothed_load_curve]
writeLoadCurve(fname, load_curve_arr)

# %% CASE: Shear X
fname = "shear_x_circ.csv"
data = np.loadtxt(f"data/{fname}", delimiter=",")
stretch = data[:, 0] - 1
t = np.linspace(0, 1, len(stretch))
load_curve = stretch / stretch.max()
plt.plot(t, load_curve, label=f"{fname} (normalized)")

# smooth out stertch curve using Savitzky-Golay filter
smoothed_load_curve = np.asarray(savgol_filter(load_curve, window_length=11, polyorder=3))
smoothed_load_curve[0] = 0
smoothed_load_curve[-1] = 1
plt.plot(t, smoothed_load_curve, label=f"{fname} (smoothed)")
load_curve_arr = np.c_[t, smoothed_load_curve]
writeLoadCurve(fname, load_curve_arr)

fname = "shear_x_rad.csv"
# reverse the data to match the time sequence
data = np.loadtxt(f"data/{fname}", delimiter=",")[::-1, :]
stretch = 1 - data[:, 0]
t = np.linspace(0, 1, len(stretch))
load_curve = stretch / stretch.max()
plt.plot(t, load_curve, label=f"{fname} (normalized)")

# smooth out stertch curve using Savitzky-Golay filter
smoothed_load_curve = np.asarray(savgol_filter(load_curve, window_length=11, polyorder=3))
smoothed_load_curve[0] = 0
smoothed_load_curve[-1] = 1
plt.plot(t, smoothed_load_curve, label=f"{fname} (smoothed)")
load_curve_arr = np.c_[t, smoothed_load_curve]
writeLoadCurve(fname, load_curve_arr)

# %% CASE: Shear Y

fname = "shear_y_rad.csv"
data = np.loadtxt(f"data/{fname}", delimiter=",")
stretch = data[:, 0] - 1
t = np.linspace(0, 1, len(stretch))
load_curve = stretch / stretch.max()
plt.plot(t, load_curve, label=f"{fname} (normalized)")

# smooth out stertch curve using Savitzky-Golay filter
smoothed_load_curve = np.asarray(savgol_filter(load_curve, window_length=11, polyorder=3))
smoothed_load_curve[0] = 0
smoothed_load_curve[-1] = 1
plt.plot(t, smoothed_load_curve, label=f"{fname} (smoothed)")
load_curve_arr = np.c_[t, smoothed_load_curve]
writeLoadCurve(fname, load_curve_arr)

fname = "shear_y_circ.csv"
# reverse the data to match the time sequence
data = np.loadtxt(f"data/{fname}", delimiter=",")[::-1, :]
stretch = 1 - data[:, 0]
t = np.linspace(0, 1, len(stretch))
load_curve = stretch / stretch.max()
plt.plot(t, load_curve, label=f"{fname} (normalized)")

# smooth out stertch curve using Savitzky-Golay filter
smoothed_load_curve = np.asarray(savgol_filter(load_curve, window_length=11, polyorder=3))
smoothed_load_curve[0] = 0
smoothed_load_curve[-1] = 1
plt.plot(t, smoothed_load_curve, label=f"{fname} (smoothed)")
load_curve_arr = np.c_[t, smoothed_load_curve]
writeLoadCurve(fname, load_curve_arr)


# %% CASE: Uniax - Constrained X
fname = "uax_cx_circ.csv"
data = np.loadtxt(f"data/{fname}", delimiter=",")
stretch = data[:, 0] - 1
t = np.linspace(0, 1, len(stretch))
load_curve = stretch / stretch.max()
plt.plot(t, load_curve, label=f"{fname} (normalized)")

# smooth out stertch curve using Savitzky-Golay filter
smoothed_load_curve = np.asarray(savgol_filter(load_curve, window_length=11, polyorder=3))
smoothed_load_curve[0] = 0
smoothed_load_curve[-1] = 1
plt.plot(t, smoothed_load_curve, label=f"{fname} (smoothed)")
load_curve_arr = np.c_[t, smoothed_load_curve]
writeLoadCurve(fname, load_curve_arr)


# %% CASE: Uniaxial - Constrained Y
fname = "uax_cy_rad.csv"
data = np.loadtxt(f"data/{fname}", delimiter=",")
stretch = data[:, 0] - 1
t = np.linspace(0, 1, len(stretch))
load_curve = stretch / stretch.max()
plt.plot(t, load_curve, label=f"{fname} (normalized)")

# smooth out stertch curve using Savitzky-Golay filter
smoothed_load_curve = np.asarray(savgol_filter(load_curve, window_length=11, polyorder=3))
smoothed_load_curve[0] = 0
smoothed_load_curve[-1] = 1
plt.plot(t, smoothed_load_curve, label=f"{fname} (smoothed)")
load_curve_arr = np.c_[t, smoothed_load_curve]
writeLoadCurve(fname, load_curve_arr)
