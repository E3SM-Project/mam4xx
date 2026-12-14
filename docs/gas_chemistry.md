# Gas-phase chemistry

`mam4::microphysics::gas_phase_chemistry` advances the reduced sulfur and
H2O2 mechanism (`pp_linoz_mam4_resus_mom_soag`, ported from EAM) through one
chemistry timestep for one grid cell. The code is in
`src/mam4xx/gas_chem_mechanism.hpp`, `gas_chem.hpp` (legacy solver), and
`gas_chem_direct.hpp` (direct solver).

## Notation and units

- $T$: temperature [K]
- $M$: air number density [molecules cm$^{-3}$]
- $[X]$: prescribed number density of oxidant $X$ (OH, NO3, HO2) [molecules cm$^{-3}$]
- $q_X$: mixing ratio of species $X$ [mol mol$^{-1}$]
- $k$: bimolecular rate coefficient [cm$^3$ molecule$^{-1}$ s$^{-1}$]
- $\lambda = k[X]$: pseudo-first-order rate coefficient [s$^{-1}$]

Oxidants are prescribed and are not updated. O3 is carried in the state array
but is not changed by this operator.

## Reactions

| ID | Reaction | Rate | Code |
| --- | --- | --- | --- |
| J1 | H2O2 + hν → products | $J(\mathrm{H_2O_2})\,q_\mathrm{H_2O_2}$ | photolysis input |
| R1 | HO2 + HO2 → H2O2 | $k_1[\mathrm{HO_2}]^2/M$ (source) | `usrrxt` |
| R2 | H2O2 + OH → H2O + HO2 | $k_2[\mathrm{OH}]\,q_\mathrm{H_2O_2}$ | `setrxt` |
| R3 | SO2 + OH → H2SO4 | $k_3[\mathrm{OH}]\,q_\mathrm{SO_2}$ | `usrrxt` |
| R4 | DMS + OH → SO2 | $k_4[\mathrm{OH}]\,q_\mathrm{DMS}$ | `setrxt` |
| R5 | DMS + OH → 0.5 SO2 + 0.5 HO2 | $k_5[\mathrm{OH}]\,q_\mathrm{DMS}$ | `usrrxt` |
| R6 | DMS + NO3 → SO2 + HNO3 | $k_6[\mathrm{NO_3}]\,q_\mathrm{DMS}$ | `setrxt` |

SO2 and H2SO4 are lumped products; the elementary reactions R3, R4, and R6
form other intermediates.

Rate coefficients:

- $k_1 = \left(3.5\times10^{-13}e^{430/T} + 1.7\times10^{-33} M e^{1000/T}\right)\left(1 + 1.4\times10^{-21}[\mathrm{H_2O}]e^{2200/T}\right)$
- $k_2 = 2.9\times10^{-12}e^{-160/T}$
- $k_3 = k_0\,0.6^{1/(1+\log_{10}^2(f_c M/1.5\times10^{-12}))}$, with
  $f_c = 3.0\times10^{-31}(300/T)^{3.3}$ and
  $k_0 = f_c M/(1 + f_c M/1.5\times10^{-12})$
- $k_4 = 9.6\times10^{-12}e^{-234/T}$
- $k_5 = 1.7\times10^{-42}e^{7810/T}\,0.21M \,/\, \left(1 + 5.5\times10^{-31}e^{7460/T}\,0.21M\right)$
  (0.21 is a fixed O2 fraction)
- $k_6 = 1.9\times10^{-13}e^{520/T}$

### Provenance

The expressions come from EAM's `chem_mech.doc` and `mo_usrrxt.F90`, which do
not cite sources. Matches found against NASA/JPL evaluations:

- $k_1$ matches Sander et al. (2006), JPL Publication 06-2, note B13.
- $k_2$ matches DeMore et al. (1997), JPL Publication 97-4, note B11.
- $k_3$ matches JPL 97-4, note I4, and its falloff formula.
- $k_4$, $k_5$, $k_6$: no matching source found. JPL 19-5 recommends
  $1.2\times10^{-11}e^{-280/T}$ for R4 (note I19) and $e^{530/T}$ for R6
  (note I40).

A match does not show which source the original authors used.

## Equations solved

Each species obeys

$$
\frac{dq}{dt} = s + a\,q,
$$

where $s$ is the source (external forcing, R1, and transfer from an upstream
species) and $a \le 0$ is minus the total first-order loss, including
heterogeneous removal. Rates are held fixed over the timestep. The only
coupling is DMS → SO2 → H2SO4.

The **direct** solver solves the backward-Euler equation for each species in
the order DMS, SO2, H2SO4, then the uncoupled species:

$$
q^{n+1} = \frac{q^n + \Delta t\,s}{1 - \Delta t\,a}.
$$

If any result is negative or not finite, the state is left unchanged and the
failure is returned.

The **legacy** solver solves the same backward-Euler system with Newton
iteration and cuts the timestep on non-convergence.

The host model chooses the solver at run time through the last argument of
`gas_phase_chemistry`, `GasChemistrySolver::Legacy` (the default) or
`GasChemistrySolver::Direct`.

## References

- DeMore, W. B., et al. (1997), *Chemical Kinetics and Photochemical Data for
  Use in Stratospheric Modeling*, Evaluation 12, JPL Publication 97-4.
  <https://ntrs.nasa.gov/citations/19970037557>
- Sander, S. P., et al. (2006), *Chemical Kinetics and Photochemical Data for
  Use in Atmospheric Studies*, Evaluation 15, JPL Publication 06-2.
  <https://ntrs.nasa.gov/citations/20090033862>
- Burkholder, J. B., et al. (2019), *Chemical Kinetics and Photochemical Data
  for Use in Atmospheric Studies*, Evaluation 19, JPL Publication 19-5.
