# Solar-system dynamics

An interactive Newtonian point-mass model with editable initial conditions, orbital trails, osculating elements and an optional perturbing body. Distances are in AU, time in years and mass in solar masses. The initial planet positions are aligned on one axis. They illustrate dynamics rather than reconstructing a historical ephemeris.

![Simulator after sixty timesteps](docs/simulation.png)

## Dynamics and validation

The interface and benchmark call the same velocity-Verlet implementation. Each step applies a half velocity kick, drifts the positions, recomputes pairwise Newtonian acceleration and completes the kick. Gravity uses G = 4π² in these units. The integration cost per step grows quadratically with body count. The asteroid belt is decorative.

The benchmark starts masses of 0.75 and 0.25 solar masses at a separation of 1 AU in a circular barycentric orbit. Their angular speed is 2π radians per year, so their relative position returns to its initial value after one year. The measured final position errors at 64, 128, 256 and 512 steps were 0.02011, 0.005042, 0.001261 and 0.0003154 AU. The [full results](docs/convergence.csv) include the maximum fractional energy excursion during each run.

## Reproduce

From the repository root, activate a Python 3.12 virtual environment and run

```sh
cd astro-sims
python -m pip install -r requirements.txt
python orbit_sim.py
python benchmark.py
MPLBACKEND=Agg python -m unittest -v
```

The benchmark isolates integration error for one circular orbit. It does not measure accuracy through close encounters. The fixed timestep and point-mass force law limit such applications. Eccentric-orbit convergence and long-duration energy bounds are natural extensions.

Numerical reference: W. C. Swope, H. C. Andersen, P. H. Berens and K. R. Wilson (1982), “A computer simulation method for the calculation of equilibrium constants for the formation of physical clusters of molecules: Application to small water clusters,” *Journal of Chemical Physics* 76, 637–649. The appendix describes the velocity form of Verlet integration.

## Implementation flow

```mermaid
flowchart TD
    I["Interactive edits"] --> V["Velocity-Verlet step"]
    K["Two-body initial state"] --> V
    V --> F["Pairwise gravity"]
    F --> V
    V --> M["Orbit display and invariants"]
    V --> E["One-period error"]
```
