#ifndef MAM4XX_GAS_CHEM_DIRECT_HPP
#define MAM4XX_GAS_CHEM_DIRECT_HPP

#include "gas_chem.hpp"

namespace mam4 {
namespace gas_chemistry {

/// Backward-Euler update of one equation, dq/dt = source + diagonal * q:
/// updated = (old + dt * source) / (1 - dt * diagonal).
/// `diagonal` is minus the total first-order loss coefficient [1/s].
KOKKOS_INLINE_FUNCTION
ImpSolOutcome solve_backward_euler_row(const Real old, const Real source,
                                       const Real diagonal, const Real dt,
                                       Real &updated) {
  if (!Kokkos::isfinite(source)) {
    return ImpSolOutcome::NonfiniteResult;
  }
  const Real denominator = 1 - dt * diagonal;
  if (!Kokkos::isfinite(denominator)) {
    return ImpSolOutcome::NonfiniteResult;
  }
  if (denominator <= 0) {
    return ImpSolOutcome::UnsafeDenominator;
  }
  const Real numerator = old + dt * source;
  if (!Kokkos::isfinite(numerator)) {
    return ImpSolOutcome::NonfiniteResult;
  }
  updated = numerator / denominator;
  if (!Kokkos::isfinite(updated)) {
    return ImpSolOutcome::NonfiniteResult;
  }
  if (updated < 0) {
    return ImpSolOutcome::NegativeResult;
  }
  return ImpSolOutcome::Converged;
}

/// Advances entries 1-30 of `base_sol` by one backward-Euler step of length
/// `delt` [s], with rates and forcing held fixed. O3 (entry 0) is not updated.
/// Units of the rate arrays are listed in gas_chem_mechanism.hpp.
///
/// On failure, `base_sol` is unchanged and `prod_out`/`loss_out` are zero. On
/// success, `prod_out`/`loss_out` are evaluated at the new state.
template <typename VectorType>
KOKKOS_INLINE_FUNCTION ImpSolOutcome
imp_sol(VectorType &base_sol, const Real reaction_rates[rxntot],
        const Real het_rates[gas_pcnst], const Real extfrc[extcnt],
        const Real delt, Real prod_out[clscnt4], Real loss_out[clscnt4]) {
  static_assert(gas_pcnst == 31 && clscnt4 == 30 && nzcnt == 32 &&
                    rxntot == 7 && extcnt == 9,
                "Cannot compile imp_sol: expected 31 state entries (O3 plus "
                "30 updated entries), 32 matrix coefficients, 7 reaction "
                "rates, and 9 forcing values. Update the backward-Euler solver "
                "if the chemistry mechanism changes.");
  // The formulas below assume implicit unknown k is state entry k+1.
  static_assert(
      []() constexpr {
        for (int k = 0; k < clscnt4; ++k) {
          if (clsmap_4[k] != k + 1 || permute_4[k] != k) {
            return false;
          }
        }
        return true;
      }(),
      "Cannot compile imp_sol: the species maps must select state entries "
      "1-30 in their array order, excluding O3 at entry 0. Update the "
      "solver indexing to match the changed species mapping.");

  for (int k = 0; k < clscnt4; ++k) {
    prod_out[k] = 0;
    loss_out[k] = 0;
  }

  // Inputs may be negative; rate coefficients may not. The solved state must
  // be nonnegative.
  bool valid_input = Kokkos::isfinite(delt) && delt > 0;
  for (int j = 0; j < gas_pcnst; ++j) {
    valid_input = valid_input && Kokkos::isfinite(base_sol[j]) &&
                  Kokkos::isfinite(het_rates[j]) &&
                  (j == o3_idx || het_rates[j] >= 0);
  }
  for (int i = 0; i < rxntot; ++i) {
    valid_input = valid_input && Kokkos::isfinite(reaction_rates[i]) &&
                  reaction_rates[i] >= 0;
  }
  for (int i = 0; i < extcnt; ++i) {
    valid_input = valid_input && Kokkos::isfinite(extfrc[i]);
  }
  if (!valid_input) {
    return ImpSolOutcome::InvalidInput;
  }

  Real independent[clscnt4] = {};
  Real matrix[nzcnt] = {};
  indprd(4, independent, reaction_rates, extfrc);
  linmat(matrix, reaction_rates, het_rates);
  for (int k = 0; k < clscnt4; ++k) {
    if (!Kokkos::isfinite(independent[k])) {
      return ImpSolOutcome::NonfiniteResult;
    }
  }
  for (int i = 0; i < nzcnt; ++i) {
    if (!Kokkos::isfinite(matrix[i])) {
      return ImpSolOutcome::NonfiniteResult;
    }
  }

  // Solve into a copy so that a failure leaves base_sol unchanged.
  Real trial[gas_pcnst] = {};
  for (int j = 0; j < gas_pcnst; ++j) {
    trial[j] = base_sol[j];
  }

  // Entries 1-4 are H2O2, H2SO4, SO2, and DMS. Solve DMS, then SO2 using the
  // new DMS, then H2SO4 using the new SO2; every other entry is independent.
  ImpSolOutcome outcome = solve_backward_euler_row(trial[4], independent[3],
                                                   matrix[5], delt, trial[4]);
  if (outcome != ImpSolOutcome::Converged) {
    return outcome;
  }

  const Real so2_source = independent[2] + matrix[4] * trial[4];
  outcome =
      solve_backward_euler_row(trial[3], so2_source, matrix[3], delt, trial[3]);
  if (outcome != ImpSolOutcome::Converged) {
    return outcome;
  }

  const Real h2so4_source = independent[1] + matrix[2] * trial[3];
  outcome = solve_backward_euler_row(trial[2], h2so4_source, matrix[1], delt,
                                     trial[2]);
  if (outcome != ImpSolOutcome::Converged) {
    return outcome;
  }

  // H2O2
  outcome = solve_backward_euler_row(trial[1], independent[0], matrix[0], delt,
                                     trial[1]);
  if (outcome != ImpSolOutcome::Converged) {
    return outcome;
  }

  // SOAG, aerosol mass, and aerosol number: forcing and removal only
  for (int k = 4; k < clscnt4; ++k) {
    outcome = solve_backward_euler_row(trial[k + 1], independent[k],
                                       matrix[k + 2], delt, trial[k + 1]);
    if (outcome != ImpSolOutcome::Converged) {
      return outcome;
    }
  }

  Real production[clscnt4] = {};
  Real loss[clscnt4] = {};
  imp_prod_loss(production, loss, trial, reaction_rates, het_rates);
  for (int k = 0; k < clscnt4; ++k) {
    production[k] = production[k] + independent[k];
    if (!Kokkos::isfinite(production[k]) || !Kokkos::isfinite(loss[k])) {
      return ImpSolOutcome::NonfiniteResult;
    }
  }

  for (int k = 0; k < clscnt4; ++k) {
    base_sol[k + 1] = trial[k + 1];
    prod_out[k] = production[k];
    loss_out[k] = loss[k];
  }
  return ImpSolOutcome::Converged;
}

} // namespace gas_chemistry
} // namespace mam4
#endif
