// Copyright (c) 2026, Battelle Memorial Institute and NTESS.
// SPDX-License-Identifier: BSD-3-Clause
#include <catch2/catch.hpp>
#include <cmath>
#include <limits>
#include <mam4xx/mam4_amicphys.hpp>

TEST_CASE("H2SO4 net production uses the incoming post-chemistry state",
          "[amicphys]") {
  using namespace mam4;
  using namespace mam4::microphysics;
  auto species = aero_species_on_device(default_aero_species());
  DeviceType::view_2d<Real> results("netprod results", 4, 3);
  Kokkos::parallel_for(
      "amicphys_netprod", 4, KOKKOS_LAMBDA(const int c) {
        constexpr int ng = max_gas(), nm = num_modes, na = num_aerosol_ids;
        Real dgn[nm], wetdens[nm], qnum[nm] = {}, qnumout[nm] = {};
        Real qnumdiag[nm][nqtendaa()] = {}, water[nm] = {}, waterout[nm] = {};
        Real qaer[na][nm] = {}, qaerout[na][nm] = {};
        Real qaerdiag[na][nm][nqtendaa()] = {};
        Real qnumcw[nm] = {}, qnumcwout[nm] = {};
        Real qnumcwdiag[nm][nqqcwtendaa()] = {};
        Real qaercw[na][nm] = {}, qaercwout[na][nm] = {};
        Real qaercwdiag[na][nm][nqqcwtendaa()] = {};
        Real q1[ng] = {}, q3[ng] = {}, qout[ng] = {};
        Real qdiag[ng][nqtendaa()] = {};
        for (int m = 0; m < nm; ++m) {
          dgn[m] = 1e-7;
          wetdens[m] = 1500;
        }
        constexpr int h = igas_h2so4;
        q1[h] = c == 1 ? 1e-10 : 2e-10;
        q3[h] = c == 0 ? 1e-10 : c == 1 ? 2e-10 : c == 2 ? 2e-10 : 1e-10;
        mam_amicphys_1subarea(species, 2, 2, c != 3, false, false, false, 60, 0,
                              false, 8, 1, 280, 90000, 1000, 1000, 1000, 0.5,
                              dgn, dgn, wetdens, q1, q3, qout, qdiag, qnum,
                              qnumout, qnumdiag, qaer, qaer, qaerout, qaerdiag,
                              water, waterout, qnumcw, qnumcwout, qnumcwdiag,
                              qaercw, qaercw, qaercwout, qaercwdiag);
        results(c, 0) = qout[h];
        results(c, 1) = q3[h];
        Real total = 0;
        for (int m = 0; m < nm; ++m)
          total += qaerout[static_cast<int>(AeroId::SO4)][m];
        results(c, 2) = total;
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), results);
  for (int c = 0; c < 4; ++c) {
    INFO("case " << c);
    REQUIRE(std::isfinite(h(c, 0)));
    REQUIRE(h(c, 0) >= 0);
    REQUIRE(std::abs(h(c, 0) - h(c, 1)) <=
            64 * std::numeric_limits<Real>::epsilon() * h(c, 1));
    REQUIRE(h(c, 2) == 0);
  }
}
