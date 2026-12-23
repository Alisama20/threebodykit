# Method

## Equations

Two bodies of masses $`1-\mu`$ and $`\mu`$ go around their centre of mass in circles. A third one is so light that it does not move them. In axes that rotate with them, the first is at $`(-\mu, 0, 0)`$, the second at $`(1-\mu, 0, 0)`$, and the third follows

```math
\ddot x - 2\dot y = \frac{\partial\Omega}{\partial x}, \qquad
\ddot y + 2\dot x = \frac{\partial\Omega}{\partial y}, \qquad
\ddot z = \frac{\partial\Omega}{\partial z},
```

```math
\Omega = \frac{x^2 + y^2}{2} + \frac{1-\mu}{r_1} + \frac{\mu}{r_2},
```

where $`r_1`$ and $`r_2`$ are the distances to the bodies. The terms with the velocity are the Coriolis force, and $`(x^2+y^2)/2`$ gives the centrifugal force.

These equations do not depend on time, so there is a constant, the one of Jacobi:

```math
C = 2\Omega - (\dot x^2 + \dot y^2 + \dot z^2).
```

The speed cannot be imaginary, so a body with a constant $`C`$ stays where $`2\Omega \ge C`$. Below the value of L1, there is a gate between the two bodies.

**Units.** The distance between the bodies is 1 and their angular velocity is 1. The unit of time is then $`\sqrt{d^3/G(m_1+m_2)}`$, by the third law of Kepler.

**Lagrange points.** L4 and L5 form an equilateral triangle with the bodies. L1, L2 and L3 are on their line, where the acceleration of a body at rest changes sign. Each one is found with the method of Brent.

## Trajectories

The integrator is the one of Dormand and Prince of order 8, with an interpolation of order 7 [1]. The coefficients come from SciPy. All the trajectories advance together in the same arrays, but each one has its own time and step, and leaves the arrays when it ends.

A trajectory stops when a function of its state goes from positive to negative: the height above each body, or the function `stop`. The time comes from a bisection of the interpolation inside the step.

## Periodic orbits

**Symmetric about a plane.** The equations are the same if $`t`$, $`y`$, $`\dot x`$ and $`\dot z`$ change sign. An orbit that crosses the plane $`y = 0`$ twice at a right angle is then periodic, because the second half is the mirror image of the first. This leaves four unknowns: $`x`$, $`z`$ and $`\dot y`$ at the first crossing, and half of the period $`\tau`$. There are three equations at the second crossing:

```math
y(\tau) = 0, \qquad \dot x(\tau) = 0, \qquad \dot z(\tau) = 0.
```

**Symmetric about a line.** The sign of $`z`$ can also change. An orbit that crosses the line between the bodies twice at a right angle is then periodic. The unknowns are $`x`$, $`\dot y`$, $`\dot z`$ and $`\tau`$, and the equations $`y = z = \dot x = 0`$ at $`\tau`$. The axial orbits, and the vertical ones of L1, L2 and L3, are of this kind.

**Without a symmetry.** The unknowns are the six components of the state and the period, and the state has to be the same after it, $`\mathbf s(T) = \mathbf s(0)`$. Any point of the orbit is a solution, so a seventh equation forbids changes along the orbit. One of the six equations follows from the others, because the Jacobi constant does not change. The orbits around L4 and L5 are of this kind.

The method of Newton solves them. The derivatives come from the matrix of the variations, $`\Phi(t) = \partial\mathbf s(t)/\partial\mathbf s(0)`$, which is integrated with the trajectory:

```math
\dot\Phi = A(t)\,\Phi, \qquad \Phi(0) = I, \qquad
A = \begin{pmatrix} 0 & I \\ \nabla\nabla\Omega & 2J \end{pmatrix}, \qquad
J = \begin{pmatrix} 0 & 1 & 0 \\ -1 & 0 & 0 \\ 0 & 0 & 0 \end{pmatrix}.
```

**Families.** With one unknown more than equations, the solutions form a line. From one orbit, the program takes a step along the tangent of that line, with a correction for its curvature, and solves the equations and another one: the solution must be in the plane normal to the tangent. It can then follow the family where the period or the position turn back [2]. The step is shorter where the line turns faster.

| Family | First orbit |
|---|---|
| Lyapunov | a small ellipse, from the linear equations around L1, L2 or L3 |
| Halo | the crossing with the family of Lyapunov, where $`\partial\dot z(\tau)/\partial z(0) = 0`$ [3] |
| Axial | another crossing with the family of Lyapunov, where $`\partial z(\tau)/\partial\dot z(0) = 0`$ |
| Vertical | a small oscillation in $`z`$ |
| Butterfly | the halo orbit of L2 where another family starts with twice the period |
| Short and long period | small ellipses around L4 or L5, with the two frequencies of the linear equations |
| Prograde and retrograde | a small circle around the second body |

**Crossings.** Where two families cross, the equations have two free directions instead of one. The matrix with the derivatives of the equations and the tangent of the first family then has a determinant of zero. That zero gives the common orbit, and the second free direction the start of the other family. For an orbit with twice the period, the derivatives are the ones after a whole turn.

`Family.find` goes along the family until the period or the Jacobi constant passes the value, and puts that value in the last equation.

## Stability and manifolds

After one period, a small error $`\delta`$ becomes $`M\delta`$, where $`M = \Phi(T)`$ is the monodromy matrix. Its eigenvalues come in pairs $`\lambda, 1/\lambda`$, and one pair is always 1. The stability index is

```math
\nu = \frac12\left(|\lambda| + \frac1{|\lambda|}\right)
```

for the largest eigenvalue. It is 1 in a stable orbit.

If $`\lambda > 1`$ is real, its eigenvector is the direction in which the trajectories leave the orbit, and the one of $`1/\lambda`$ is the direction in which they arrive. `manifold` moves some points of the orbit a little in that direction, and follows them forwards or backwards in time. Their surface is a tube. In the plane, it separates the trajectories that go through the gate of L1 or L2 from the ones that turn back [4].

## Tests

- The positions of the Lagrange points, and 14 orbits with their Jacobi constant, period and stability, against the catalogue of the Jet Propulsion Laboratory.
- The periods of the small orbits around L4 and L5, and around L1, L2 and L3, against the linear equations.
- The orbit of Arenstorf [5], a usual test for integrators.
- Trajectories against another integration, in axes that do not rotate and with two moving masses.
- An ellipse of Kepler, when the second mass is almost zero.
- The motion back to the first state, and the Jacobi constant.
- The mass ratio at which L4 and L5 are no longer stable, 0.0385.

## References

1. E. Hairer, S. P. Nørsett and G. Wanner, *Solving Ordinary Differential Equations I*, Springer (1993).
2. H. B. Keller, Numerical solution of bifurcation and nonlinear eigenvalue problems, in *Applications of Bifurcation Theory*, Academic Press (1977).
3. K. C. Howell, Three-dimensional, periodic, 'halo' orbits, *Celestial Mechanics* 32, 53 (1984).
4. W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross, *Dynamical Systems, the Three-Body Problem and Space Mission Design* (2011).
5. R. F. Arenstorf, Periodic solutions of the restricted three body problem representing analytic continuations of Keplerian elliptic motions, *American Journal of Mathematics* 85, 27 (1963).
