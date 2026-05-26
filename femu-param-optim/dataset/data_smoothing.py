import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit

circ_data = np.loadtxt('./circ_rawdata.csv', delimiter=',', skiprows=1)
rad_data = np.loadtxt('./rad_rawdata.csv', delimiter=',', skiprows=1)

# sort the data by stretch
circ_data = circ_data[np.argsort(circ_data[:, 0])]
rad_data = rad_data[np.argsort(rad_data[:, 0])]


def func_c(x, c1, c2, c3, c4, c5):  # smoothing function (trial & error to find a good fit)
    y = x - 1
    return c1 * np.exp(c2 * y) + c3 + c4 * y + c5 * y**2


popt_circ, _ = curve_fit(func_c, circ_data[:, 0],
                         circ_data[:, 1], maxfev=100000, bounds=(0, np.inf))
popt_rad, _ = curve_fit(func_c, rad_data[:, 0], rad_data[:, 1], maxfev=100000, bounds=(0, np.inf))


def circ_interp(x): return func_c(x, *popt_circ)
def rad_interp(x): return func_c(x, *popt_rad)


# circ_interp = interp1d(circ_data[:, 0], circ_data[:, 1], kind="linear")
# rad_interp = interp1d(rad_data[:, 0], rad_data[:, 1], kind="linear")

stretch_circ = np.geomspace(min(circ_data[:, 0]), max(circ_data[:, 0]), num=100)
stretch_rad = np.geomspace(min(rad_data[:, 0]), max(rad_data[:, 0]), num=100)

# plot the raw and interpolated data
# plt.figure(figsize=(12, 6))
# plt.plot(stretch_rad, rad_interp(stretch_rad), '.-', label='Rad Interpolated')
# plt.xlabel('Stretch')
# plt.ylabel('Stress')
# plt.legend()
# plt.show()

stress_circ = circ_interp(stretch_circ)
stress_rad = rad_interp(stretch_rad)
# force the stress in the undeformed config to zero
stress_circ[0] = 0
stress_rad[0] = 0
# save the data
np.savetxt('./circ_smooth.csv', np.c_[stretch_circ, stress_circ],
           delimiter=',', header='Stretch,Stress', comments='')
np.savetxt('./rad_smooth.csv', np.c_[stretch_rad, stress_rad],
           delimiter=',', header='Stretch,Stress', comments='')


# make the data isotropic
interp_circ_inv = interp1d(stress_circ, stretch_circ, kind='linear')
interp_rad_inv = interp1d(stress_rad, stretch_rad, kind='linear')

stress_common = np.linspace(0, min(max(stress_circ), max(stress_rad)), num=100)
stretch_circ_common = interp_circ_inv(stress_common)
stretch_rad_common = interp_rad_inv(stress_common)
stretch_common = (stretch_rad_common + stretch_circ_common) / 2


# plt.plot(stretch_circ_common, stress_common, 'r-', label='Circ Isotropic')
# plt.plot(stretch_rad_common, stress_common, 'b-', label='Rad Isotropic')
plt.plot(stretch_common, stress_common, 'k--', label='Isotropic Average')

plt.scatter(circ_data[:, 0], circ_data[:, 1], c='r', marker='x', label='Circ Raw Data', alpha=0.5)
plt.scatter(rad_data[:, 0], rad_data[:, 1], c='b', marker='x', label='Rad Raw Data', alpha=0.5)

plt.plot(stretch_circ, stress_circ, 'ro-', label='Circ Smooth')
plt.plot(stretch_rad, stress_rad, 'bo-', label='Rad Smooth')

plt.xlabel('Stretch')
plt.ylabel('Stress')
plt.legend()
plt.savefig('./data_smoothed.png', dpi=200)

np.savetxt('./isotropic_smooth.csv', np.c_[stretch_common, stress_common],
           delimiter=',', header='Stretch,Stress', comments='')
