#include "mamboxx.hpp"
#include "python.hpp"

#include <mam4xx/aero_config.hpp>
#include <mam4xx/aero_modes.hpp>
#include <mam4xx/aero_species.hpp>
#include <mam4xx/atmosphere.hpp>
#include <mam4xx/mam4.hpp>

#include <ekat_assert.hpp>
#include <ekat_team_policy_utils.hpp>
#include <string>

// Unresolved questions/issues:
// 1. How do we accommodate different numbers of vertical levels? mam4::nlev
//    is currently a compile-time parameter.
// 2. We need an AtmosphereState instead of an immutable AtmosphereConfig, in
//    which water vapor/ice/etc are tracked and evolved. This means additional
//    input data in the YAML file. See the DryAtmosphere struct in
//    mam_coupling.hpp for the essentials.
// 3. How do we handle emissions and external forcing? Use input from the YAML
// file?

namespace mamboxx {

namespace {

using View1D = mam4::DeviceType::view_1d<Real>;
using View2D = mam4::DeviceType::view_2d<Real>;
using ThreadTeam = mam4::ThreadTeam;
using TeamPolicyFactory =
    ekat::TeamPolicyFactory<ekat::KokkosTypes<ekat::DefaultDevice>::ExeSpace>;

using Microphysics = mam4::microphysics::Microphysics;
using DropMixNuc = mam4::aerosol_cloud_interaction::DropMixNuc;

struct Processes {
  std::unique_ptr<Microphysics> microphysics;
  std::unique_ptr<DropMixNuc> dropmixnuc;
};

// FIXME: probably needs a better name
enum class AerosolCategory {
  Interstitial,
  Cloudborne,
};

template <typename T>
std::vector<std::string> gather_names_from_mapped_ids(
    const std::map<std::string, T> &indices_for_names) {
  std::vector<std::string> names(indices_for_names.size());
  for (auto iter = mode_indices_for_names.begin();
       iter != mode_indices_for_names.end(); ++iter) {
    names[int(iter->second)] = iter->first;
  }
  return std::move(names);
}

void copy_vector_to_view(mam4::ColumnView device_view,
                         const std::vector<Real> &vec,
                         HostColumnView host_view) {
  for (int k = 0; k < vec.size(); ++k) {
    host_view[k] = vec[k];
  }
  Kokkos::deep_copy(device_view, host_view);
}

void copy_vector_to_view(mam4::ConstColumnView device_view,
                         const std::vector<Real> &vec,
                         HostColumnView host_view) {
  for (int k = 0; k < vec.size(); ++k) {
    host_view[k] = vec[k];
  }
  mam4::ColumnView non_const_view((Real *)device_view.data(), mam4::nlev);
  Kokkos::deep_copy(non_const_view, host_view);
}

void copy_view_to_vector(mam4::ColumnView device_view, std::vector<Real> &vec,
                         HostColumnView host_view) {
  Kokkos::deep_copy(host_view, device_view);
  vec.resize(host_view.size());
  for (int k = 0; k < vec.size(); ++k) {
    vec[k] = host_view[k];
  }
}

void copy_mixing_ratios_to_device(
    State &state, int m, AerosolCategory category, const std::string &mode_name,
    const AerosolMixingRatiosConfig &mixing_ratios, HostColumnView host_view) {
  auto aero_species_names = gather_names_from_mapped_ids(aero_ids_for_names);
  if (category == AerosolCategory::Interstitial)
    copy_vector_to_view(state.prognostics.n_mode_i[m],
                        mixing_ratios.number_mixing_ratio, host_view);
  else // category == AerosolCategory::Cloudborne
    copy_vector_to_view(state.prognostics.n_mode_c[m],
                        mixing_ratios.number_mixing_ratio, host_view);
  for (int s = 0; s < 7; ++s) {
    auto aero_id = mam4::mode_aero_species(m, s);
    auto aero_name = aero_species_names[int(aero_id)];
    auto s_iter = mixing_ratios.mass_mixing_ratios.find(aero_name);
    if (s_iter != mixing_ratios.mass_mixing_ratios.end()) {
      // The mixing ratio was specified in input.
      if (category == AerosolCategory::Interstitial)
        copy_vector_to_view(state.prognostics.q_aero_i[m][s], s_iter->second,
                            host_view);
      else // category == AerosolCategory::Cloudborne
        copy_vector_to_view(state.prognostics.q_aero_c[m][s], s_iter->second,
                            host_view);
    } else {
      // The mixing ratio is zero.
      if (category == AerosolCategory::Interstitial)
        Kokkos::deep_copy(state.prognostics.q_aero_i[m][s], 0);
      else // category == AerosolCategory::Cloudborne
        Kokkos::deep_copy(state.prognostics.q_aero_c[m][s], 0);
    }
    // FIXME: what about cloudborne aerosols?
  }
}

std::tuple<Processes, State> initialize(const Config &config) {
  int nlev = config.atmosphere.temperature.size();
  EKAT_REQUIRE(nlev == mam4::nlev,
               "requested number of vertical levels ("
                   << nlev << ") differs from compile-time value ("
                   << mam4::nlev
                   << ") -- reconfigure with MAM4XX_NUM_VERTICALS");

  Processes processes = {};
  if (config.control.microphysics.enable) {
    processes.microphysics = std::make_unique<Microphysics>(config.control.microphysics);
  }

  State state = {};
  state.atmosphere = mam4::Atmosphere(nlev,
                                      create_column_view(nlev), // temperature
                                      create_column_view(nlev), // pressure
                                      create_column_view(nlev), // qv
                                      create_column_view(nlev), // qc
                                      create_column_view(nlev), // nqc
                                      create_column_view(nlev), // qi
                                      create_column_view(nlev), // nqi
                                      create_column_view(nlev), // z
                                      create_column_view(nlev), // hdp
                                      create_column_view(nlev), // intp
                                      create_column_view(nlev), // cf
                                      create_column_view(nlev), // w
                                      config.atmosphere.pblh);

  state.prognostics = mam4::Prognostics(nlev);
  for (int m = 0; m < mam4::AeroConfig::num_modes(); ++m) {
    state.prognostics.n_mode_i[m] = create_column_view(nlev);
    state.prognostics.n_mode_c[m] = create_column_view(nlev);
    for (int a = 0; a < mam4::AeroConfig::num_aerosol_ids(); ++a) {
      state.prognostics.q_aero_i[m][a] = create_column_view(nlev);
      state.prognostics.q_aero_c[m][a] = create_column_view(nlev);
      state.prognostics.uptkaer[m][a] = create_column_view(nlev);
    }
    for (int g = 0; g < mam4::AeroConfig::num_gas_ids(); ++g) {
      state.prognostics.q_gas[g] = create_column_view(nlev);
      state.prognostics.q_gas_avg[g] = create_column_view(nlev);
    }
  }

  auto mode_names = gather_names_from_mapped_ids(mode_indices_for_names);
  auto gas_species_names = gather_names_from_mapped_ids(gas_ids_for_names);

  // copy data to the device
  auto host_view = create_host_column_view(nlev);
  copy_vector_to_view(state.atmosphere.temperature,
                      config.atmosphere.temperature, host_view);
  copy_vector_to_view(state.atmosphere.pressure, config.atmosphere.pressure,
                      host_view);
  copy_vector_to_view(state.atmosphere.vapor_mixing_ratio,
                      config.atmosphere.vapor_mixing_ratio, host_view);
  // FIXME: etc

  for (int m = 0; m < mam4::AeroConfig::num_modes(); ++m) {
    auto m_iter = config.aerosols.modes.find(mode_names[m]);
    EKAT_REQUIRE(m_iter != config.aerosols.modes.end(),
                 "Missing aerosol mode: " << mode_names[m]);
    copy_mixing_ratios_to_device(state, m, AerosolCategory::Interstitial,
                                 mode_names[m], m_iter->second.interstitial,
                                 host_view);
    copy_mixing_ratios_to_device(state, m, AerosolCategory::Cloudborne,
                                 mode_names[m], m_iter->second.cloudborne,
                                 host_view);
    for (int g = 0; g < int(mam4::GasId::NumSpecies); ++g) {
      auto gas_name = gas_species_names[g];
      auto g_iter = config.gases.mass_mixing_ratios.find(gas_name);
      if (g_iter != config.gases.mass_mixing_ratios.end()) {
        copy_vector_to_view(state.prognostics.q_gas[g], g_iter->second,
                            host_view);
      }
    }
  }
  return std::make_tuple(std::move(processes), state);
}

void step(const Processes &processes, State &state, Real dt) {
  if (processes.microphysics.get() != nullptr) {
    processes.microphysics->step(state.atmosphere, state.prognostics,
                                 state.microphysics.location,
                                 state.microphysics.external_conditions,
                                 state.microphysics.invariants, dt);
  }
}

void update_diagnostics(const Processes &processes, const State &state, Real dt,
                        Diagnostics &diagnostics) {
  mam4::Diagnostics diags = {};
  if (processes.microphysics.get() != nullptr) {
    processes.microphysics->compute_diagnostics(state.atmosphere,
                                                state.prognostics, diags);
  }
}

void finalize(const State &state, Result &result) {
  auto host_view = create_host_column_view(mam4::nlev);

  // copy data out of the state
  for (auto iter = mode_indices_for_names.begin();
       iter != mode_indices_for_names.end(); ++iter) {
    std::string mode_name = iter->first;
    mam4::ModeIndex mode_index = iter->second;
    copy_view_to_vector(
        state.prognostics.n_mode_i[int(mode_index)],
        result.aerosols.modes[mode_name].interstitial.number_mixing_ratio,
        host_view);
    copy_view_to_vector(
        state.prognostics.n_mode_c[int(mode_index)],
        result.aerosols.modes[mode_name].cloudborne.number_mixing_ratio,
        host_view);
    for (auto iter = aero_ids_for_names.begin();
         iter != aero_ids_for_names.end(); ++iter) {
      std::string aero_name = iter->first;
      mam4::AeroId aero_id = iter->second;
      copy_view_to_vector(
          state.prognostics.q_aero_i[int(mode_index)][int(aero_id)],
          result.aerosols.modes[mode_name]
              .interstitial.mass_mixing_ratios[aero_name],
          host_view);
      copy_view_to_vector(
          state.prognostics.q_aero_i[int(mode_index)][int(aero_id)],
          result.aerosols.modes[mode_name]
              .cloudborne.mass_mixing_ratios[aero_name],
          host_view);
    }
    for (auto iter = gas_ids_for_names.begin(); iter != gas_ids_for_names.end();
         ++iter) {
      std::string gas_name = iter->first;
      mam4::GasId gas_id = iter->second;
      copy_view_to_vector(state.prognostics.q_gas[int(gas_id)],
                          result.gases.mass_mixing_ratios[gas_name], host_view);
    }
  }
}

} // anonymous namespace

Result run(const Config &config) {
  Diagnostics diagnostics = {};

  auto [processes, state] = initialize(config);

  fprintf(stderr, "Running for %d time steps (dt = %g)...\n", config.time.nstep, config.time.dt);
  for (int i = 0; i < config.time.nstep; ++i) {
    step(processes, state, config.time.dt);
    update_diagnostics(processes, state, config.time.dt, diagnostics);
  }

  if (!config.verification.checks.empty()) {
    run_verification_checks(config, state);
  } else {
    fprintf(stderr, "No verification checks specified!\n");
  }

  Result result = {};
  finalize(state, result);
  return result;
}

} // namespace mamboxx
