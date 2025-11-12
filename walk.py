import numpy as np
from typing import Literal

_GRIDS = Literal["square", "hex"]

squareSteps = [np.array([1,0]), np.array([-1,0]), np.array([0,1]), np.array([0,-1])]
hexSteps = [np.array([1,0]), np.array([-1,0]),
            np.array([1,1]), np.array([1,-1]),
            np.array([-1,1]), np.array([-1,-1])] #Using axial coordinates, see https://www.redblobgames.com/grids/hexagons/

_STEPS = Literal["squareSteps", "hexSteps"]

def simulateSimpleWalk(steps, possibleSteps, onlyEndpoint = True):
    gen = np.random.default_rng()

    if onlyEndpoint:
        endpoint = np.array([0,0])
        for i in range(steps):
            endpoint += gen.choice(possibleSteps)
        return endpoint
    else:
        path = gen.choice(possibleSteps, steps)
        return path

def distance(point, type_: _GRIDS = "square"):
    if type_ == "square":
        return np.linalg.norm(point)
    elif type_ == "hex":
        return np.sqrt(point[0]**2+point[1]**2 - point[0]*point[1]) #https://doi.org/10.1117/1.JEI.22.1.010502

def meanDistSim(samples, Ns, type_: _GRIDS, possibleSteps, verbose = False):
    meanR = []
    stdDevR = []

    for n in Ns:
        Rs = []
        if verbose: print(f"Simulating {n} steps")
        for i in range(samples):
            endpoint = simulateSimpleWalk(int(n), possibleSteps)
            Rs.append(distance(endpoint, type_))
        meanR.append(np.mean(Rs))
        stdDevR.append(np.std(Rs))
    return meanR, stdDevR

def main():
    point = simulateSimpleWalk(20, hexSteps)
    print(str(point[0]**2+point[1]**2 + point[0]*point[1]))
    print(distance(point, "hex"))

if __name__ == "__main__":
    main()