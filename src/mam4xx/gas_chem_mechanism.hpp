#ifndef MAM4XX_GAS_CHEM_HPP
#define MAM4XX_GAS_CHEM_HPP

#include "mam4_math.hpp"
#include <mam4xx/mam4_config.hpp>

#include <ekat_kokkos_types.hpp>

// pp_linoz_mam4_resus_mom_soag
// Generated code.
// Authors: Oscar Diaz-Ibarra (odiazib@sandia.gov)
//          Mike Schmidt (mjschm@sandia.gov)
//
// Units, for arrays as prepared by gas_phase_chemistry (after adjrxt):
//   rxt[0], rxt[2..6]: first-order rate coefficients [1/s]
//   rxt[1]:            H2O2 source from HO2 + HO2 [mol/mol/s]
//   het_rates:         first-order removal coefficients [1/s]
//   extfrc:            external forcing divided by air number density
//                      [work-array units/s]
// See docs/gas_chemistry.md for the reactions and rate expressions.
namespace mam4 {
namespace gas_chemistry {

constexpr int nabscol = 2;    // number of absorbing densities
constexpr int rxntot = 7;     // number of total reactions
constexpr int gas_pcnst = 31; // number of gas phase species
constexpr int nzcnt = 32;     // number of non-zero matrix entries
constexpr int clscnt4 = 30;   // number of species in implicit class
constexpr int extcnt = 9;     // number of species with external forcing
constexpr int nfs = 8;        // number of fixed species
constexpr int o3_idx = 0;     // index of O3
constexpr int indexm = 0;     // index of total atm density in invariant array
constexpr auto permute_4 = Kokkos::to_array<int>(
    {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14,
     15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29});
constexpr auto clsmap_4 = Kokkos::to_array<int>(
    {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30});
constexpr auto adv_mass = Kokkos::to_array<Real>(
    {47.998200,     34.013600,  98.078400,     64.064800, 62.132400,
     12.011000,     115.107340, 12.011000,     12.011000, 12.011000,
     135.064039,    58.442468,  250092.672000, 1.007400,  115.107340,
     12.011000,     58.442468,  250092.672000, 1.007400,  135.064039,
     58.442468,     115.107340, 12.011000,     12.011000, 12.011000,
     250092.672000, 1.007400,   12.011000,     12.011000, 250092.672000,
     1.007400});

KOKKOS_INLINE_FUNCTION
void setrxt(Real rates[rxntot], const Real temp) {
  rates[2] = 2.9000000000e-12 * mam4::exp(-160.000000 / temp);
  rates[4] = 9.6000000000e-12 * mam4::exp(-234.000000 / temp);
  rates[6] = 1.9000000000e-13 * mam4::exp(520.000000 / temp);
} // setrxt

KOKKOS_INLINE_FUNCTION
void set_rates(Real rxt_rates[rxntot], Real sol[gas_pcnst]) {
  // rate_const*H2O2
  rxt_rates[0] *= sol[1];
  // rate_const*OH*H2O2
  rxt_rates[2] *= sol[1];
  // rate_const*OH*SO2
  rxt_rates[3] *= sol[3];
  // rate_const*OH*DMS
  rxt_rates[4] *= sol[4];
  // rate_const*OH*DMS
  rxt_rates[5] *= sol[4];
  // rate_const*NO3*DMS
  rxt_rates[6] *= sol[4];
} // set_rates

KOKKOS_INLINE_FUNCTION
void adjrxt(Real rate[rxntot], const Real inv[nfs], const Real m) {
  rate[2] *= inv[4];
  rate[3] *= inv[4];
  rate[4] *= inv[4];
  rate[5] *= inv[4];
  rate[6] *= inv[5];
  rate[1] *= inv[6] * inv[6] / m;
} // adjrxt

template <typename VectorType>
KOKKOS_INLINE_FUNCTION void
imp_prod_loss(Real prod[clscnt4], Real loss[clscnt4], const VectorType &y,
              const Real rxt[rxntot], const Real het_rates[gas_pcnst]) {
  const Real zero = 0;
  loss[0] = (het_rates[1] + rxt[0] + rxt[2]) * y[1];
  prod[0] = zero;
  loss[1] = het_rates[2] * y[2];
  prod[1] = rxt[3] * y[3];
  loss[2] = (het_rates[3] + rxt[3]) * y[3];
  prod[2] = (rxt[4] + 0.500000 * rxt[5] + rxt[6]) * y[4];
  loss[3] = (het_rates[4] + rxt[4] + rxt[5] + rxt[6]) * y[4];
  prod[3] = zero;
  for (int i = 4; i < clscnt4; ++i) {
    loss[i] = het_rates[i + 1] * y[i + 1];
    prod[i] = zero;
  }
} // imp_prod_loss

KOKKOS_INLINE_FUNCTION
void indprd(const int class_id, Real prod[clscnt4], const Real rxt[rxntot],
            const Real extfrc[extcnt]) {
  const Real zero = 0;
  // this is hard-coded to 4 outside of this function
  if (class_id == 1) {
    prod[0] = zero;
  } else if (class_id == 4) {
    prod[0] = +rxt[1];
    prod[1] = zero;
    prod[2] = +extfrc[0];
    prod[3] = zero;
    prod[4] = +extfrc[8];
    prod[5] = +extfrc[1];
    prod[6] = zero;
    prod[7] = zero;
    prod[8] = zero;
    prod[9] = zero;
    prod[10] = zero;
    prod[11] = zero;
    prod[12] = +extfrc[5];
    prod[13] = +extfrc[2];
    prod[14] = zero;
    prod[15] = zero;
    prod[16] = zero;
    prod[17] = +extfrc[6];
    prod[18] = zero;
    prod[19] = zero;
    prod[20] = zero;
    prod[21] = zero;
    prod[22] = zero;
    prod[23] = zero;
    prod[24] = zero;
    prod[25] = zero;
    prod[26] = +extfrc[3];
    prod[27] = +extfrc[4];
    prod[28] = zero;
    prod[29] = +extfrc[7];
  } // indprd
}

KOKKOS_INLINE_FUNCTION
void linmat(Real mat[nzcnt], const Real rxt[rxntot],
            const Real het_rates[gas_pcnst]) {
  mat[0] = -(+rxt[0] + rxt[2] + het_rates[1]);
  mat[1] = -(+het_rates[2]);
  mat[2] = +rxt[3];
  mat[3] = -(+rxt[3] + het_rates[3]);
  mat[4] = +rxt[4] + 0.500000 * rxt[5] + rxt[6];
  mat[5] = -(+rxt[4] + rxt[5] + rxt[6] + het_rates[4]);
  for (int k = 4; k < clscnt4; ++k) {
    mat[k + 2] = -het_rates[k + 1];
  }
} // linmat

} // namespace gas_chemistry
} // namespace mam4
#endif
