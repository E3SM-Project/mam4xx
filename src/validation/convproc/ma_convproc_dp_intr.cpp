// mam4xx: Copyright (c) 2022,
// Battelle Memorial Institute and
// National Technology & Engineering Solutions of Sandia, LLC (NTESS)
// SPDX-License-Identifier: BSD-3-Clause

#include <catch2/catch.hpp>

#include <mam4xx/convproc.hpp>
#include <validation.hpp>

using namespace skywalker;

namespace {

void init_scratch(
    Kokkos::View<Real *>
        scratch1Dviews[mam4::ConvProc::Col1DViewInd::NumScratch]) {
  const mam4::ConvProc::Config config_;
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::q],
                 config_.nlev * mam4::aero_model::pcnst);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::mu], 1 + config_.nlev);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::md], 1 + config_.nlev);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::eudp], config_.nlev);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::dudp], config_.nlev);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::eddp], config_.nlev);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::dddp], config_.nlev);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::rhoair], config_.nlev);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::zmagl], config_.nlev);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::zmagl], config_.nlev);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::gath],
                 (1 + config_.nlev) * mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::chat],
                 (1 + config_.nlev) * mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::conu],
                 (1 + config_.nlev) * mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::cond],
                 (1 + config_.nlev) * mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::dconudt_wetdep],
                 (1 + config_.nlev) * mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::dconudt_activa],
                 (1 + config_.nlev) * mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::fa_u], config_.nlev);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::dcondt],
                 config_.nlev * mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::dcondt_wetdep],
                 config_.nlev * mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::dcondt_prevap],
                 config_.nlev * mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::dcondt_prevap_hist],
                 config_.nlev * mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::dcondt_resusp],
                 config_.nlev * mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::wd_flux],
                 mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::sumactiva],
                 mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::sumaqchem],
                 mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::sumprevap],
                 mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::sumprevap_hist],
                 mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::sumresusp],
                 mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::sumwetdep],
                 mam4::ConvProc::pcnst_extd);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::x_ratio], config_.nlev);
  Kokkos::resize(scratch1Dviews[mam4::ConvProc::dcondt_transport],
                 config_.nlev * mam4::ConvProc::pcnst_extd);
}

void get_input(const Input &input, const std::string &name, const int size,
               std::vector<Real> &host, mam4::ColumnView &dev) {
  host = input.get_array(name);
  dev = mam4::validation::create_column_view(size);

  EKAT_ASSERT(host.size() == size);
  auto host_view = Kokkos::create_mirror_view(dev);
  for (int n = 0; n < size; ++n)
    host_view[n] = host[n];
  Kokkos::deep_copy(dev, host_view);
}
void get_input(const Input &input, const std::string &name, const int rows,
               const int cols, std::vector<Real> &host,
               Kokkos::View<Real * [mam4::aero_model::pcnst],
                            Kokkos::MemoryUnmanaged> &dev) {
  host = input.get_array(name);
  mam4::ColumnView col_view = mam4::validation::create_column_view(rows * cols);
  dev = Kokkos::View<Real **, Kokkos::MemoryUnmanaged>(col_view.data(), rows,
                                                       cols);
  EKAT_ASSERT(host.size() == rows * cols);
  {
    std::vector<std::vector<Real>> matrix(rows, std::vector<Real>(cols));
    for (int j = 0, n = 0; j < cols; ++j)
      for (int i = 0; i < rows; ++i, ++n)
        matrix[i][j] = host[n];
    auto host_view = Kokkos::create_mirror_view(dev);
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j < cols; ++j)
        host_view(i, j) = matrix[i][j];
    Kokkos::deep_copy(dev, host_view);
  }
}
template <int COLS>
void set_output(Output &output, const std::string &name, const int rows,
                const int cols, std::vector<Real> &host,
                const Kokkos::View<Real *[COLS]> &dev) {
  host.resize(rows * cols);
  auto host_view = Kokkos::create_mirror_view(dev);
  Kokkos::deep_copy(host_view, dev);
  for (int j = 0, n = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i, ++n) {
      host[n] = host_view(i, j);
    }
  output.set(name, host);
}
} // namespace
void ma_convproc_dp_intr(Ensemble *ensemble) {
  // We don't need any settings for this particular test.
  // Settings settings = ensemble->settings();

  auto aero_species =
      mam4::aero_species_on_device(mam4::default_aero_species());

  // Run the ensemble.
  ensemble->process([=](const Input &input, Output &output) {
    const int nlev = 72;
    const int nsrflx = 6;
    const int pcnst = mam4::aero_model::pcnst;

    // Fetch ensemble parameters as arrays
    auto dt_arr = input.get_array("dt");
    auto nsrflx_arr = input.get_array("nsrflx");
    auto jt_arr = input.get_array("jt");
    auto maxg_arr = input.get_array("maxg");
    auto ideep_arr = input.get_array("ideep");
    auto lengath_arr = input.get_array("lengath");

    const Real dt = dt_arr[0];
    const int jt = std::round(jt_arr[0]);
    const int maxg = std::round(maxg_arr[0]);

    // Convert to C++ index by subtracting one.
    const int ktop = jt - 1;
    const int kbot = maxg;

    int mmtoo_prevap_resusp[pcnst];
    {
      const int resusp[pcnst] = {0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
                                 0,  0,  0,  0,  0,  31, 33, 34, 32, 29,
                                 30, 35, -2, 31, 34, 30, 35, -2, 29, 30,
                                 31, 32, 33, 34, 35, -2, 33, 32, 35, -2};
      for (int i = 0; i < pcnst; ++i)
        mmtoo_prevap_resusp[i] = resusp[i] - 1;
    }

    std::vector<Real> temperature_host, pmid_host, qnew_host, mu_host, md_host,
        du_host, eu_host, ed_host, dp_host, dpdry_host, cldfrac_host,
        icwmr_host, rprd_host, evapc_host, doconvproc_host, species_class_host,
        dqdt_host, qsrflx_host;
    mam4::ColumnView temperature_dev, pmid_dev, mu_dev, md_dev, du_dev, eu_dev,
        ed_dev, dp_dev, dpdry_dev, cldfrac_dev, icwmr_dev, rprd_dev, evapc_dev,
        doconvproc_dev, species_class_dev;

    Kokkos::View<Real *[pcnst]> dqdt_dev("dqdt", nlev, pcnst);
    Kokkos::View<bool *> dotend_dev("dotend", pcnst);
    Kokkos::View<Real *[nsrflx]> qsrflx_dev("qsrflx", pcnst, nsrflx);
    Kokkos::View<Real *[pcnst], Kokkos::MemoryUnmanaged> qnew_dev;

    get_input(input, "state_pdeldry", nlev, dpdry_host, dpdry_dev);
    get_input(input, "state_t", nlev, temperature_host, temperature_dev);
    get_input(input, "state_pmid", nlev, pmid_host, pmid_dev);
    get_input(input, "qnew", nlev, pcnst, qnew_host, qnew_dev);
    get_input(input, "dp_frac", nlev, cldfrac_host, cldfrac_dev);
    get_input(input, "icwmrdp", nlev, icwmr_host, icwmr_dev);
    get_input(input, "rprddp", nlev, rprd_host, rprd_dev);
    get_input(input, "evapcdp", nlev, evapc_host, evapc_dev);
    get_input(input, "mu", nlev, mu_host, mu_dev);
    get_input(input, "md", nlev, md_host, md_dev);
    get_input(input, "du", nlev, du_host, du_dev);
    get_input(input, "eu", nlev, eu_host, eu_dev);
    get_input(input, "ed", nlev, ed_host, ed_dev);
    get_input(input, "dp", nlev, dp_host, dp_dev);
    get_input(input, "species_class", pcnst, species_class_host,
              species_class_dev);

    // get_input(input, "doconvproc", pcnst, doconvproc_host, doconvproc_dev);
    //
    Kokkos::View<Real *>
        scratch1Dviews[mam4::ConvProc::Col1DViewInd::NumScratch];
    init_scratch(scratch1Dviews);
    auto team_policy = mam4::ThreadTeamPolicy(1u, 1u);
    // diagnostic outputs (not checked against the Fortran reference)
    mam4::DeviceType::view_2d<Real> conv_transport_tend(
        "conv_transport_tend", mam4::aero_model::pcnst, nlev);
    mam4::DeviceType::view_2d<Real> conv_incloud_wetdep_tend(
        "conv_incloud_wetdep_tend", mam4::aero_model::pcnst, nlev);
    Kokkos::parallel_for(
        team_policy, KOKKOS_LAMBDA(const mam4::ThreadTeam &team) {
          Real cldfrac[nlev], icwmr[nlev], pmid[nlev], rprd[nlev], dpdry[nlev],
              evapc[nlev], du[nlev], eu[nlev], ed[nlev], dp[nlev],
              temperature[nlev], dqdt[nlev][pcnst], qsrflx[pcnst][nsrflx];
          int species_class[pcnst];
          bool dotend[pcnst];
          for (int i = 0; i < nlev; ++i) {
            cldfrac[i] = cldfrac_dev[i];
            icwmr[i] = icwmr_dev[i];
            temperature[i] = temperature_dev[i];
            pmid[i] = pmid_dev[i];
            rprd[i] = rprd_dev[i];
            dpdry[i] = dpdry_dev[i] / 100.0;
            evapc[i] = evapc_dev[i];
            du[i] = du_dev[i];
            eu[i] = eu_dev[i];
            ed[i] = ed_dev[i];
            dp[i] = dp_dev[i];
          }
          for (int i = 0; i < pcnst; ++i) {
            species_class[i] = species_class_dev[i];
          }
          auto dqdt_view = Kokkos::View<Real **, Kokkos::MemoryUnmanaged>(
              &dqdt[0][0], nlev, pcnst);
          const bool convproc_do_aer = true;
          const bool convproc_do_gas = true;
          mam4::convproc::ma_convproc_dp_intr(
              team, aero_species, scratch1Dviews, convproc_do_aer,
              convproc_do_gas, mam4::ConvectiveFlags(), nlev, temperature, pmid,
              dpdry, dt, cldfrac, icwmr, rprd, evapc, du, eu, ed, dp, ktop,
              kbot, qnew_dev, species_class, mmtoo_prevap_resusp, dqdt_view,
              qsrflx, dotend, conv_transport_tend, conv_incloud_wetdep_tend);

          for (int i = 0; i < nlev; ++i) {
            for (int j = 0; j < pcnst; ++j) {
              dqdt_dev(i, j) = dqdt_view(i, j);
            }
          }
          for (int i = 0; i < pcnst; ++i) {
            for (int j = 0; j < nsrflx; ++j) {
              qsrflx_dev(i, j) = qsrflx[i][j];
            }
          }
          for (int j = 0; j < pcnst; ++j) {
            dotend_dev(j) = dotend[j];
          }
        });
    set_output(output, "dqdt", nlev, pcnst, dqdt_host, dqdt_dev);
    set_output(output, "qsrflx", pcnst, nsrflx, qsrflx_host, qsrflx_dev);
    {
      std::vector<Real> host(pcnst);
      auto host_view = Kokkos::create_mirror_view(dotend_dev);
      Kokkos::deep_copy(host_view, dotend_dev);
      for (int i = 0; i < pcnst; ++i) {
        host[i] = host_view(i);
      }
      output.set("dotend", host);
    }
  });
}
