# Problem

Learn the distribution of steady fluid simulation states on irregular mesh
graphs when only a short prefix of each training trajectory is available.

The first benchmark in this workspace is `pOnEllipse`: surface pressure on a
2D ellipse for different Reynolds numbers and ellipse heights. Each simulation
is represented as a graph whose nodes are boundary mesh points and whose target
is the pressure field over many time states. A valid solution receives the mesh
geometry and conditioning variables and must generate pressure-field samples
that match the full equilibrium distribution of held-out simulations.

The second packaged benchmark is `uvpAroundEllipseInDist`: velocity and
pressure fields around the same 2D ellipse on a larger interior flow graph. A
valid solution must generate samples of the full `u`, `v`, and `p` state
distribution for held-out simulations.

The problem definition is method-agnostic. Future methods may use any model
family that consumes the same local files and writes the prediction artifact
format expected by `scripts/evaluate.sh`.
