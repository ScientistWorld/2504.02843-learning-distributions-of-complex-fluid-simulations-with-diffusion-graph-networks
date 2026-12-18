# Problem

Learn the distribution of equilibrium states of an unsteady flow on an
irregular mesh graph, when only a short stretch of each training simulation is
available.

The benchmark is `pOnEllipse`: the surface pressure on a 2D ellipse in laminar
vortex-shedding flow. Each simulation is a graph whose nodes are the points of
the ellipse's surface mesh (about 70 nodes). A simulation is set by its
Reynolds number (Re), the ellipse's thickness, the channel height and, in one
test split, a 10-degree angle of attack. After an initial transient, the
pressure field cycles through a periodic set of states. The task is: given only
the mesh geometry and these parameters of an unseen simulation, generate
pressure fields whose distribution matches that simulation's full equilibrium
distribution (about three shedding periods, 60-98 states).

What is available:

- **Training data:** 5000 simulations (Re 500-1000, thickness 0.5-0.8), each
  with only its first 10 consecutive equilibrium states. That is roughly a
  quarter of one shedding period, so no training simulation shows its own full
  distribution.
- **Development data:** 25 in-distribution simulations with their full
  trajectories. Use them to measure progress, not to train on.
- **Test inputs:** the conditioning node table, with no pressure state, for
  every test simulation. The test simulations are 25 in-distribution
  simulations plus five shifted settings: lower Re (400-500), higher Re
  (1000-1100), thinner ellipses (0.45-0.5), thicker ellipses (0.8-0.9) and a
  10-degree angle of attack.

The problem definition is method-agnostic. A solution may use any model family
that reads these files and writes prediction files in the format described in
`briefing/evaluation.md`.
