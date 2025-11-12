#Goal is to simulate at least two types of random walks on a 2D grid

#- Get mean distance R from origin and its std. dev. as 
#a function of a number of steps n, samples per n > 10^4
#- Check, that R(n) ~ c n^a for some c and a 

import lzma
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import walk



def power_law(N, c, a):
    return c * N**a

def fitAndPlot(Ns, meanR, stdDevR, plot = True):
    popt, pcov = curve_fit(power_law, Ns, meanR, sigma=stdDevR, absolute_sigma=True)
    c_fit, a_fit = popt
    c_err, a_err = np.sqrt(np.diag(pcov))

    print(f"Fit results: c = {c_fit:.3f} ± {c_err:.3f}, a = {a_fit:.3f} ± {a_err:.3f}")

    if plot:
        plt.errorbar(Ns, meanR, yerr=stdDevR, fmt='o', capsize=5, label='Simulation data')

        N_fit = np.linspace(min(Ns), max(Ns), 100)
        R_fit = power_law(N_fit, c_fit, a_fit)
        plt.plot(N_fit, R_fit, 'r-', label=f'Fit: R = {c_fit:.2f} * N^{a_fit:.2f}')

        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel('Number of Steps (N)')
        plt.ylabel('Mean Distance ⟨R⟩')
        plt.title('Random Walk: Mean Distance vs. Steps')
        plt.legend()
        plt.grid(True, which="both", linestyle="--", linewidth=0.5)
        plt.show()

runSquareSimulation = False
saveSquareSimulation = True
runHexSimulation = False
saveHexSimulation = True

samples = 10**4
points = 15

Ns = np.logspace(1, 3, points)

if runSquareSimulation: 
    print("Running the simulation for square grid")
    squareRs, squareRsigma = walk.meanDistSim(samples, Ns, "square", walk.squareSteps, verbose = True)
    if saveSquareSimulation:
        with lzma.open("square.data", "wb") as data_file:
            pickle.dump((squareRs, squareRsigma), data_file)
else:
    print("Loading data from square grid simulation")
    with lzma.open("square.data", "rb") as data_file:
        squareRs, squareRsigma = pickle.load(data_file)

print("Fitting for the square grid")
fitAndPlot(Ns, squareRs, squareRsigma)

if runHexSimulation: 
    print("Running the simulation for hexagonal grid")
    hexRs, hexRsigma = walk.meanDistSim(samples, Ns, "hex", walk.hexSteps, verbose = True)
    if saveHexSimulation:
        with lzma.open("hex.data", "wb") as data_file:
            pickle.dump((hexRs, hexRsigma), data_file)
else:
    print("Loading data from hexagonal grid simulation")
    with lzma.open("hex.data", "rb") as data_file:
        hexRs, hexRsigma = pickle.load(data_file)

print("Fitting for the hexagonal grid")
fitAndPlot(Ns, hexRs, hexRsigma)

