#ifndef MAM4XX_MICROPHYSICS_GAS_CHEMISTRY_HPP
#define MAM4XX_MICROPHYSICS_GAS_CHEMISTRY_HPP

#include "gas_chem.hpp"
#include "mo_photo.hpp"

namespace mam4 {

namespace microphysics {
// ================================================================
//  Gas Phase Chemistry
// ================================================================
// number of gases+aerosols species
using mam4::gas_chemistry::gas_pcnst;
// number of species with external forcing
using mam4::gas_chemistry::extcnt;
// number of invariants
using mam4::gas_chemistry::nfs;
// number of chemical reactions
using mam4::gas_chemistry::rxntot;
// number of photolysis reactions
using mam4::mo_photo::phtcnt;

// index of total atm density in invariant array
using mam4::gas_chemistry::indexm;

/// Performs gas phase chemistry calculations on a single level of a single
/// atmospheric column.
///
/// @param[in] temp        temperature [K]
/// @param[in] dt          chemistry timestep [s]
/// @param[in] photo_rates photolysis rates [1/s]
/// @param[in] extfrc      external forcing [molecules/cm^3/s]
/// @param[in] invariants  prescribed number densities [molecules/cm^3]:
///                        M, N2, O2, H2O, OH, NO3, HO2, O3
/// @param[in] het_rates   first-order removal coefficients [1/s]
/// @param[in,out] qq      species mixing ratios; O3 (entry 0) is not updated
/// @param[in] solver      gas-chemistry solver (legacy by default)
///
/// A successful result means that `qq` was advanced through the full requested
/// interval `dt`. On failure, the direct solver leaves `qq` unchanged; the
/// legacy solver keeps only its accepted internal substeps. Callers must check
/// the result and must not treat `qq` as a completed chemistry step when
/// `success()` is false.
///
/// @return Status and accounting information for the implicit solve.
template <typename VectorType>
KOKKOS_INLINE_FUNCTION gas_chemistry::ImpSolResult gas_phase_chemistry(
    // in
    const Real temp, const Real dt,
    const Real photo_rates[mam4::mo_photo::phtcnt], const Real extfrc[extcnt],
    const Real invariants[nfs], const Real het_rates[gas_pcnst],
    // inout
    VectorType &qq,
    // in
    const gas_chemistry::GasChemistrySolver solver =
        gas_chemistry::GasChemistrySolver::Legacy) {

  // index of total atm density in invariant array
  // FIXME: Hardwired indices, should be obtained from a config file
  constexpr int ndx_h2so4 = 2;
  constexpr int synoz_ndx = -1;

  // Following (indices (ndxes?) are taken from mam4 validation data and
  // translated from 1-based indices to 0-based indices)
  constexpr int usr_HO2_HO2_ndx = 1, usr_DMS_OH_ndx = 5, usr_SO2_OH_ndx = 3,
                inv_h2o_ndx = 3;

  //=====================================================================
  // ... set rates for "tabular" and user specified reactions
  //=====================================================================
  Real reaction_rates[rxntot];
  mam4::gas_chemistry::setrxt(reaction_rates, // out
                              temp);          // in

  // set reaction rates based on chemical invariants
  mam4::gas_chemistry::usrrxt(reaction_rates,                       // out
                              temp, invariants, invariants[indexm], // in
                              usr_HO2_HO2_ndx, usr_DMS_OH_ndx,      // in
                              usr_SO2_OH_ndx,                       // in
                              inv_h2o_ndx);                         // in

  mam4::gas_chemistry::adjrxt(reaction_rates,                  // out
                              invariants, invariants[indexm]); // in

  //===================================
  // Photolysis rates at time = t(n+1)
  //===================================

  // compute the rate of change from forcing
  Real extfrc_rates[extcnt]; // [1/s]
  for (int mm = 0; mm < extcnt; ++mm) {
    extfrc_rates[mm] = extfrc[mm] / invariants[indexm];
  }

  //===========================
  // Class solution algorithms
  //===========================

  // copy photolysis rates into reaction_rates (assumes photolysis rates come
  // first)
  for (int i = 0; i < phtcnt; ++i) {
    reaction_rates[i] = photo_rates[i];
  }

  using mam4::gas_chemistry::clscnt4;
  Real prod_out[clscnt4], loss_out[clscnt4];

  if (solver == gas_chemistry::GasChemistrySolver::Legacy) {
    bool factor[gas_chemistry::legacy::itermax];
    for (int i = 0; i < gas_chemistry::legacy::itermax; ++i) {
      factor[i] = true;
    }
    Real epsilon[clscnt4];
    gas_chemistry::legacy::imp_slv_inti(epsilon);
    return gas_chemistry::legacy::imp_sol(qq, reaction_rates, het_rates,
                                          extfrc_rates, dt, factor, epsilon,
                                          prod_out, loss_out);
  }

  const auto outcome = mam4::gas_chemistry::imp_sol(
      qq, reaction_rates, het_rates, extfrc_rates, dt, prod_out, loss_out);
  gas_chemistry::ImpSolResult result;
  result.outcome = outcome;
  result.requested_interval = dt;
  if (outcome == gas_chemistry::ImpSolOutcome::Converged) {
    result.accepted_steps = 1;
    result.accepted_interval = dt;
    return result;
  }
  result.failed_attempts = 1;
  printf("WARNING gas_phase_chemistry: direct solver failed with outcome %d; "
         "chemistry state was left unchanged\n",
         static_cast<int>(outcome));
  return result;
}

} // namespace microphysics
} // namespace mam4
#endif
