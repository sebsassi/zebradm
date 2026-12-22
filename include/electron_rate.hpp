/*
Copyright (c) 2026 Sebastian Sassi

Permission is hereby granted, free of charge, to any person obtaining a copy of 
this software and associated documentation files (the "Software"), to deal in 
the Software without restriction, including without limitation the rights to 
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies 
of the Software, and to permit persons to whom the Software is furnished to do 
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all 
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR 
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, 
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER 
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, 
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE 
SOFTWARE.
*/
#pragma once

#include <algorithm>

#include <zest/grid_evaluator.hpp>

#include "moments.hpp"
#include "polynomial.hpp"
#include "ragged_table.hpp"
#include "expansions.hpp"
#include "zebra_angle_integrator.hpp"

namespace zdm
{


[[nodiscard]] constexpr QuantityOf<reduced_mass> auto
reduced_mass_of(QuantityOf<mass> auto m1, QuantityOf<mass> auto m2) noexcept
{
    return mpu::quantity_cast<reduced_mass>(m1*m2/(m1 + m2));
}

template <DistType dist_type, RespType resp_type>
class ElectronRateCalculator {};

template <>
class ElectronRateCalculator<DistType::iso, RespType::iso>
{
public:
    ElectronRateCalculator() = default;
    ElectronRateCalculator(
        std::size_t max_radon_order, std::size_t resp_order, std::size_t trunc_order):
        m_shell_glq_nodes(std::min(max_radon_order + resp_order, trunc_order)),
        m_shell_glq_weights(std::min(max_radon_order + resp_order, trunc_order)),
        m_angle_integrator{max_radon_order},
        m_grid_evaluator{resp_order} {}

    void resize(std::size_t max_radon_order, std::size_t resp_order, std::size_t trunc_order)
    {
        m_shell_glq_nodes.resize(std::min(max_radon_order + resp_order, trunc_order));
        m_shell_glq_weights.resize(std::min(max_radon_order + resp_order, trunc_order));
        m_angle_integrator.resize(max_radon_order);
    }

    decltype(auto) energy_differential_rate(
        IsotropicRadonMomentSpan<const double, MomentSet::identity> velocity_dist_moments,
        QuantityOf<speed> auto max_speed,
        QuantityOf<mass> auto dm_mass,
        QuantityOf<energy_density> auto dm_energy_density,
        QuantityOf<cross_section> auto dm_electron_cross_section,
        IsotropicZernikeVectorSpan<const double> target_response,
        QuantityOf<momentum_transfer> auto max_momentum_transfer,
        QuantityOf<mass_density> auto target_density,
        const contiguous_quantity_range_of<velocity> auto& lab_velocities,
        const contiguous_quantity_range_of<energy> auto& energies,
        contiguous_quantity_tensor_of<energy_differential_rate_per_unit_mass, 2> auto&& out)
    {
        assert(
            max_speed > zero                   // distribution must have finite support
            && dm_mass > zero                  // DM must be massive and not exotic
            && dm_energy_density >= zero       // No negative energies, but zero density is fine
            && max_momentum_transfer > zero    // respose must have support
            && target_density > zero);         // target is ordinary matter

        assert(target_response.extent(0) == energies.size());
        assert(
            out.extent(0) == lab_velocities.size()
            && out.extent(1) == energies.size());

        zest::gl::gl_nodes_and_weights<zest::gl::UnpackedLayout, zest::gl::GLNodeStyle::cos>(
                m_shell_glq_nodes, m_shell_glq_weights, m_shell_glq_nodes.size() & 1);

        const quantity inv_max_speed = 1.0/max_speed;

        // All physical units should be in the prefactor. The integration
        // happens with dimensionless quantities.
        const quantity prefactor = scattering_rate_prefactor(
                max_speed, dm_mass, dm_energy_density, target_density, dm_electron_cross_section,
                max_momentum_transfer);

        for (std::size_t i = 0; i < lab_velocities.size(); ++i)
        {
            const quantity lab_speed = lab_velocities[i].magnitude();
            generate_optimal_momentum_grid(
                    lab_speed, energies, max_speed, max_momentum_transfer, dm_mass);
            calculate_shells(energies, dm_mass, inv_max_speed, max_momentum_transfer);
            evaluate_aiwrt(
                    velocity_dist_moments, inv_max_speed,
                    target_response,
                    lab_speed, energies);
            apply_integration_measure();

            using Rate = std::remove_cvref_t<decltype(out)>::value_type;
            for (std::size_t j = 0; j < energies.size(); ++j)
                out[i, j] = (prefactor*util::sum(m_aiwrt_grid[j])).in(Rate::unit);
        }

        return out;
    }

    decltype(auto) energy_differential_rate(
        IsotropicRadonMomentSpan<const double, MomentSet::identity> velocity_dist_moments,
        QuantityOf<speed> auto max_speed,
        QuantityOf<mass> auto dm_mass,
        QuantityOf<energy_density> auto dm_energy_density,
        QuantityOf<cross_section> auto dm_electron_cross_section,
        IsotropicZernikeVectorSpan<const double> target_response,
        const contiguous_quantity_range_of<momentum_transfer> auto& max_momentum_transfers,
        QuantityOf<mass_density> auto target_density,
        const contiguous_quantity_range_of<velocity> auto& lab_velocities,
        const contiguous_quantity_range_of<energy> auto& energies,
        contiguous_quantity_tensor_of<energy_differential_rate_per_unit_mass, 2> auto&& out)
    {
        assert(
            max_speed > zero                   // distribution must have finite support
            && dm_mass > zero                  // DM must be massive and not exotic
            && dm_energy_density >= zero       // No negative energies, but zero density is fine
            && target_density > zero);         // target is ordinary matter

        assert(max_momentum_transfers.size() == energies.size());
        assert(target_response.extent(0) == energies.size());
        assert(
            out.extent(0) == lab_velocities.size()
            && out.extent(1) == energies.size());

        for (auto max_momentum_transfer : max_momentum_transfers)
            assert(max_momentum_transfer > 0); // Response must have support

        zest::gl::gl_nodes_and_weights<zest::gl::UnpackedLayout, zest::gl::GLNodeStyle::cos>(
                m_shell_glq_nodes, m_shell_glq_weights, m_shell_glq_nodes.size() & 1);

        const quantity inv_max_speed = 1.0/max_speed;

        for (std::size_t i = 0; i < lab_velocities.size(); ++i)
        {
            const quantity lab_speed = lab_velocities[i].magnitude();
            generate_optimal_momentum_grid(
                    lab_speed, energies, max_speed, max_momentum_transfers, dm_mass);
            calculate_shells(energies, dm_mass, inv_max_speed, max_momentum_transfers);
            evaluate_aiwrt(
                    velocity_dist_moments, inv_max_speed,
                    target_response,
                    lab_speed, energies);
            apply_integration_measure();

            for (std::size_t j = 0; j < energies.size(); ++j)
            {
                // All physical units should be in the prefactor. The integration
                // happens with dimensionless quantities.
                const quantity prefactor = scattering_rate_prefactor(
                        max_speed, dm_mass, dm_energy_density, target_density,
                        dm_electron_cross_section, max_momentum_transfers[j]);

                using Rate = std::remove_cvref_t<decltype(out)>::value_type;
                out[i, j] = (prefactor*util::sum(m_aiwrt_grid[j])).in(Rate::unit);
            }
        }

        return out;
    }

    /*
        Because the velocity distribution has a cut off at the maximum
        velocity, the weighted angle-integrated Radon transform is not smooth
        at the shell parameter value `1 - vlab/vmax`. As a result, to maintain
        good convergence, the momentum integral needs to be segmented.
    */
    void generate_optimal_momentum_grid(
        QuantityOf<speed> auto lab_speed,
        contiguous_quantity_range_of<energy> auto energies,
        QuantityOf<speed> auto max_speed,
        QuantityOf<momentum_transfer> auto max_momentum_transfer,
        QuantityOf<mass> auto dm_mass)
    {
        assert(max_momentum_transfer > zero && dm_mass > zero);

        m_shell_grid.clear();

        const quantity inv_max_momentum = 1.0/max_momentum_transfer;
        const quantity speed_lo = mpu::abs(max_speed - lab_speed);
        const quantity speed_hi = max_speed + lab_speed;
        const quantity momentum_lo = dm_mass*speed_lo;
        const quantity momentum_hi = dm_mass*speed_hi;

        const auto normalized_momentum_lo
            = static_cast<double>((inv_max_momentum*momentum_lo).in(mpu::one));
        const auto normalized_momentum_hi
            = static_cast<double>((inv_max_momentum*momentum_hi).in(mpu::one));

        const double normalized_momentum_lo_sq = intpow<2>(normalized_momentum_lo);
        const double normalized_momentum_hi_sq = intpow<2>(normalized_momentum_hi);

        const quantity kinetic_energy_lo = 0.5*dm_mass*intpow<2>(speed_lo);
        const quantity kinetic_energy_hi = 0.5*dm_mass*intpow<2>(speed_hi);
        const quantity inverse_max_kinetic_energy = 2.0*dm_mass*intpow<2>(inv_max_momentum);
        for (std::size_t i = 0; i < energies.size(); ++i)
        {
            generate_optimal_momentum_grid(
                    energies[i], inverse_max_kinetic_energy,
                    kinetic_energy_hi, kinetic_energy_lo,
                    normalized_momentum_hi_sq, normalized_momentum_lo_sq,
                    normalized_momentum_hi, normalized_momentum_lo);
        }
    }

    void generate_optimal_momentum_grid(
        QuantityOf<speed> auto lab_speed,
        contiguous_quantity_range_of<energy> auto energies,
        QuantityOf<speed> auto max_speed,
        contiguous_quantity_range_of<momentum_transfer> auto max_momentum_transfers,
        QuantityOf<mass> auto dm_mass)
    {
        assert(energies.size() == max_momentum_transfers.size());
        assert(dm_mass > zero);
        for (auto max_momentum_transfer : max_momentum_transfers)
            assert(max_momentum_transfer > zero);

        m_shell_grid.clear();

        const quantity speed_lo = mpu::abs(max_speed - lab_speed);
        const quantity speed_hi = max_speed + lab_speed;
        const quantity momentum_lo = dm_mass*speed_lo;
        const quantity momentum_hi = dm_mass*speed_hi;

        const quantity kinetic_energy_lo = 0.5*dm_mass*intpow<2>(speed_lo);
        const quantity kinetic_energy_hi = 0.5*dm_mass*intpow<2>(speed_hi);

        for (std::size_t i = 0; i < energies.size(); ++i)
        {
            const quantity inv_max_momentum = 1.0/max_momentum_transfers[i];
            const quantity inverse_max_kinetic_energy = 2.0*dm_mass*intpow<2>(inv_max_momentum);

            const auto normalized_momentum_lo
                = static_cast<double>((inv_max_momentum*momentum_lo).in(mpu::one));
            const auto normalized_momentum_hi
                = static_cast<double>((inv_max_momentum*momentum_lo).in(mpu::one));

            const double normalized_momentum_lo_sq = intpow<2>(normalized_momentum_lo);
            const double normalized_momentum_hi_sq = intpow<2>(normalized_momentum_hi);

            generate_optimal_momentum_grid(
                    energies[i], inverse_max_kinetic_energy,
                    kinetic_energy_hi, kinetic_energy_lo,
                    normalized_momentum_hi_sq, normalized_momentum_lo_sq,
                    normalized_momentum_hi, normalized_momentum_lo);
        }
    }

private:
    void evaluate_aiwrt(
        IsotropicRadonMomentSpan<const double, MomentSet::identity> velocity_dist_moments,
        QuantityOf<inverse(speed)> auto inv_max_speed,
        IsotropicZernikeVectorSpan<const double> target_response,
        QuantityOf<speed> auto lab_speed,
        contiguous_quantity_range_of<energy> auto energies)
    {
        m_aiwrt_grid.reshape<RaggedTable<double>::offset_source>(m_shell_grid.offsets());
        m_angle_integrator.integrate(
                velocity_dist_moments,
                static_cast<double>((lab_speed*inv_max_speed).in(mpu::one)),
                m_shell_grid.flatten(), m_aiwrt_grid.flatten());

        m_response_grid.reshape<RaggedTable<double>::offset_source>(m_normalized_momentum_grid.offsets());
        m_grid_evaluator.resize(target_response[0].order(), m_response_grid.size());

        for (std::size_t i = 0; i < energies.size(); ++i)
        {
            m_grid_evaluator.evaluate(
                    target_response[i],
                    m_normalized_momentum_grid[i], m_response_grid[i]);
            std::span<double> aiwrt = m_aiwrt_grid[i];
            std::span<const double> interval_weights = m_interval_half_widths[i];

            const std::size_t num_nodes = m_shell_glq_nodes.size();
            const std::size_t num_intervals = aiwrt.size()/num_nodes;
            for (std::size_t k = 0; k < num_intervals; ++k)
            {
                for (std::size_t l = 0; l < num_nodes; ++l)
                    aiwrt[num_nodes*k + l] *= interval_weights[k]*m_shell_glq_weights[l];
            }
        }

        util::mul(m_aiwrt_grid.flatten(), m_normalized_momentum_grid.flatten());
    }

    void apply_integration_measure()
    {
            auto flat_aiwrt = m_aiwrt_grid.flatten();
            auto flat_normalized_momenta = m_normalized_momentum_grid.flatten();
            for (std::size_t k = 0; k <flat_aiwrt.size(); ++k)
                flat_aiwrt[k] *= util::intpow<3>(flat_normalized_momenta[k]);
    }

    [[nodiscard]] static constexpr QuantityOf<energy_differential_rate_per_unit_mass> auto
    scattering_rate_prefactor(
        QuantityOf<speed> auto max_speed,
        QuantityOf<mass> auto dm_mass,
        QuantityOf<energy_density> auto dm_energy_density,
        QuantityOf<mass_density> auto target_density,
        QuantityOf<cross_section> auto dm_electron_cross_section,
        QuantityOf<momentum_transfer> auto max_momentum_transfer) noexcept
    {
        assert(dm_mass > zero && target_density > zero);

        constexpr quantity const_denominator
            = 2.0*codata2022::fine_structure_constant
                *intpow<3>(1.0*planck_constant*speed_of_light_in_vacuum);
        constexpr quantity const_prefactor = 1.0/const_denominator;

        const quantity red_mass = reduced_mass_of(dm_mass, (1.0*codata2022::electron_mass).in(dm_mass.unit));
        const quantity numerator
            = dm_energy_density*dm_electron_cross_section*intpow<4>(max_momentum_transfer);
        const quantity denominator = target_density*dm_mass*intpow<2>(red_mass)*max_speed;
        return const_prefactor*numerator/denominator;
    }

    void generate_optimal_momentum_grid(
        QuantityOf<energy> auto energy_transfer,
        QuantityOf<inverse(energy)> auto inverse_max_kinetic_energy,
        QuantityOf<energy> auto kinetic_energy_hi,
        QuantityOf<energy> auto kinetic_energy_lo,
        double normalized_momentum_hi_sq,
        double normalized_momentum_lo_sq,
        double normalized_momentum_hi,
        double normalized_momentum_lo)
    {
        const auto normalized_mom_sq_floor
            = static_cast<double>(
                (inverse_max_kinetic_energy*energy_transfer).in(mpu::one));

        // Kinematically forbidden; bail out
        if (energy_transfer > kinetic_energy_hi)
        {
            m_normalized_momentum_grid.append(0);
            m_interval_half_widths.append(0);
        }
        // Does not reach down to discontinuity; single segment
        else if (energy_transfer > kinetic_energy_lo)
        {
            assert(normalized_momentum_hi_sq >= normalized_mom_sq_floor);

            const double normalized_momentum_hi_min
                = normalized_momentum_hi
                    - std::sqrt(normalized_momentum_hi_sq - normalized_mom_sq_floor);
            if (1.0 < normalized_momentum_hi_min)
            {
                m_normalized_momentum_grid.append(0);
                m_interval_half_widths.append(0);
                return;
            }

            const double normalized_momentum_hi_max
                = normalized_momentum_hi
                    + std::sqrt(normalized_momentum_hi_sq - normalized_mom_sq_floor);

            const std::array<std::array<double, 2>, 1> intervals = {
                std::array<double, 2>{
                    normalized_momentum_hi_min,
                    std::min(normalized_momentum_hi_max, 1.0),
                },
            };
            std::span<double> momenta
                = m_normalized_momentum_grid.append(m_shell_glq_nodes.size());
            generate_momenta_on(intervals, momenta);
            m_interval_half_widths.append(half_widths_from(intervals));
        }
        // Segmented integral to avoid loss of accuracy from discontinuity
        else
        {
            assert(normalized_momentum_hi_sq >= normalized_mom_sq_floor);
            assert(normalized_momentum_lo_sq >= normalized_mom_sq_floor);

            const double normalized_momentum_hi_min
                = normalized_momentum_hi
                    - std::sqrt(normalized_momentum_hi_sq - normalized_mom_sq_floor);
            if (1.0 < normalized_momentum_hi_min)
            {
                m_normalized_momentum_grid.append(0);
                m_interval_half_widths.append(0);
                return;
            }

            const double normalized_momentum_lo_min
                = normalized_momentum_lo
                    - std::sqrt(normalized_momentum_lo_sq - normalized_mom_sq_floor);
            if (1.0 < normalized_momentum_lo_min)
            {
                const std::array<std::array<double, 2>, 1> intervals = {
                    std::array<double, 2>{
                        normalized_momentum_hi_min,
                        1.0,
                    },
                };
                std::span<double> normalized_momenta
                    = m_normalized_momentum_grid.append(m_shell_glq_nodes.size());
                generate_momenta_on(intervals, normalized_momenta);
                m_interval_half_widths.append(half_widths_from(intervals));
                return;
            }

            const double normalized_momentum_lo_max
                = normalized_momentum_lo
                    + std::sqrt(normalized_momentum_lo_sq - normalized_mom_sq_floor);
            if (1.0 < normalized_momentum_lo_max)
            {
                const std::array<std::array<double, 2>, 2> intervals = {
                    std::array<double, 2>{
                        normalized_momentum_hi_min,
                        normalized_momentum_lo_min,
                    },
                    std::array<double, 2>{
                        normalized_momentum_lo_min,
                        1.0,
                    },
                };
                std::span<double> normalized_momenta
                    = m_normalized_momentum_grid.append(2*m_shell_glq_nodes.size());
                generate_momenta_on(intervals, normalized_momenta);
                m_interval_half_widths.append(half_widths_from(intervals));
                return;
            }

            const double normalized_momentum_hi_max
                = normalized_momentum_hi
                    + std::sqrt(normalized_momentum_hi_sq - normalized_mom_sq_floor);

            const std::array<std::array<double, 2>, 3> intervals = {
                std::array<double, 2>{
                    normalized_momentum_hi_min,
                    normalized_momentum_lo_min,
                },
                std::array<double, 2>{
                    normalized_momentum_lo_min,
                    normalized_momentum_lo_max,
                },
                std::array<double, 2>{
                    normalized_momentum_lo_max,
                    std::min(normalized_momentum_hi_max, 1.0),
                },
            };
            std::span<double> normalized_momenta
                = m_normalized_momentum_grid.append(3*m_shell_glq_nodes.size());
            generate_momenta_on(intervals, normalized_momenta);
            m_interval_half_widths.append(half_widths_from(intervals));
        }

    }

    template <std::size_t N>
    void generate_momenta_on(
        const std::array<std::array<double, 2>, N>& momentum_intervals,
        std::span<double> normalized_momenta) noexcept
    {
        const std::size_t num_nodes = m_shell_glq_nodes.size();
        assert(normalized_momenta.size() == N*num_nodes);

        for (std::size_t i = 0; i < N; ++i)
        {
            std::span<double> interval_momenta = normalized_momenta.subspan(i*num_nodes, num_nodes);
            const double mid_point = 0.5*(momentum_intervals[i][1] + momentum_intervals[i][0]);
            const double half_width = 0.5*(momentum_intervals[i][1] - momentum_intervals[i][0]);
            assert(half_width > 0);
            for (std::size_t j = 0; j < num_nodes; ++j)
            {
                const double momentum = half_width*m_shell_glq_nodes[j] + mid_point;
                interval_momenta[j] = momentum;
            }
        }
    }

    void calculate_shells(
        const contiguous_quantity_range_of<energy> auto& energies,
        QuantityOf<mass> auto dm_mass,
        QuantityOf<inverse(speed)> auto inv_max_speed,
        const contiguous_quantity_range_of<momentum_transfer> auto& max_momentum_transfers) noexcept
    {
        assert(dm_mass > zero);

        // Lots of things are inverted to minimize the amount of division
        // operations in loops.
        const quantity inv_momentum_exchange_limit = 0.5*inv_max_speed/dm_mass;

        m_shell_grid.reshape<RaggedTable<double>::offset_source>(m_normalized_momentum_grid.offsets());
        for (std::size_t i = 0; i < energies.size(); ++i)
        {
            assert(energies[i] >= zero);
            const auto inv_normalized_momentum_exchange_limit
                = static_cast<double>((0.5*max_momentum_transfers[i]*inv_momentum_exchange_limit).in(mpu::one));
            const quantity inv_max_energy = inv_max_speed/max_momentum_transfers[i];
            const auto normalized_energy = static_cast<double>((energies[i]*inv_max_energy).in(mpu::one));
            std::span<const double> normalized_momenta = m_normalized_momentum_grid[i];
            std::span<double> shells = m_shell_grid[i];
            for (std::size_t j = 0; j < normalized_momenta.size(); ++i)
                shells[j] = static_cast<double>(
                        normalized_momenta[j]*inv_normalized_momentum_exchange_limit
                            + normalized_energy/normalized_momenta[j]);
        }
    }

    void calculate_shells(
        const contiguous_quantity_range_of<energy> auto& energies,
        QuantityOf<mass> auto dm_mass,
        QuantityOf<inverse(speed)> auto inv_max_speed,
        QuantityOf<momentum_transfer> auto max_momentum_transfer) noexcept
    {
        assert(dm_mass > zero);

        // Lots of things are inverted to minimize the amount of division
        // operations in loops.
        const quantity inv_momentum_exchange_limit = 0.5*inv_max_speed/dm_mass;
        const auto inv_normalized_momentum_exchange_limit
            = static_cast<double>((0.5*max_momentum_transfer*inv_momentum_exchange_limit).in(mpu::one));
        const quantity inv_max_energy = inv_max_speed/max_momentum_transfer;

        m_shell_grid.reshape<RaggedTable<double>::offset_source>(m_normalized_momentum_grid.offsets());
        for (std::size_t i = 0; i < energies.size(); ++i)
        {
            assert(energies[i] >= zero);
            const auto normalized_energy = static_cast<double>((energies[i]*inv_max_energy).in(mpu::one));
            std::span<const double> normalized_momenta = m_normalized_momentum_grid[i];
            std::span<double> shells = m_shell_grid[i];
            for (std::size_t j = 0; j < normalized_momenta.size(); ++i)
                shells[j] = static_cast<double>(
                        normalized_momenta[j]*inv_normalized_momentum_exchange_limit
                            + normalized_energy/normalized_momenta[j]);
        }
    }

    template <typename T, std::size_t N>
    [[nodiscard]] static constexpr std::array<T, N>
    half_widths_from(const std::array<std::array<T, 2>, N>& intervals) noexcept
    {
        return [&]<std::size_t... I>(
            const std::array<std::array<T, 2>, N>& intervals, std::index_sequence<I...>)
        {
            return std::array<T, N>{0.5*(intervals[I][1] - intervals[I][0])...};
        }(intervals, std::make_index_sequence<N>{});
    }

    std::vector<double> m_shell_glq_nodes;
    std::vector<double> m_shell_glq_weights;
    RaggedTable<double> m_normalized_momentum_grid;
    RaggedTable<double> m_interval_half_widths;
    RaggedTable<double> m_shell_grid;
    RaggedTable<double> m_response_grid;
    RaggedTable<double> m_aiwrt_grid;
    zebra::AngleIntegrator<DistType::iso, RespType::iso> m_angle_integrator;
    zest::zt::IsotropicGridEvaluator m_grid_evaluator;
};


} // namespace zdm
