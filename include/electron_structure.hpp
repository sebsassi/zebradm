/*
Copyright (c) 2024-2026 Sebastian Sassi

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

#include <bit>

#include <zest/sh_glq_transformer.hpp>

#include "units.hpp"
#include "utility.hpp"
#include "vector.hpp"
#include "polynomial.hpp"
#include "types.hpp"
#include "expansions.hpp"
#include "legendre.hpp"

namespace zdm
{

namespace detail
{

// Integer powers of two as floating point numbers
//
// This implementation has been designed to be fast, not robust. Arguments
// below -1022 map to zero.
[[nodiscard]] constexpr double exp2(std::int16_t n) noexcept
{
    // Contains IEEE 754 bit manipulation
    //
    // If you struggle to understand this code, look up how IEEE 754 double
    // precision floating point numbers are defined.

    // Arguments < -1022 map to zero; not dealing with subnormal numbers here.
    constexpr std::int16_t exponent_offset = 1023;
    const auto exponent = std::uint16_t(std::max(n + exponent_offset, 0));

    constexpr std::uint16_t mask_off_top_5_bits = 0b0000011111111111;
    constexpr std::uint64_t mantissa_length = 52;
    return std::bit_cast<double>(std::uint64_t(exponent & mask_off_top_5_bits) << mantissa_length);
}

// Generate an array of powers of `x`
template <std::size_t N>
[[nodiscard]] constexpr auto powers_of(auto x) noexcept
{
    // The naive way of just multiplying the previous value by `x` to get the
    // next value leads to every value depending on the previous value, which
    // doesn't allow for any instruction level parallelism. We implement a
    // more sophisticated algorithm as follows:
    //     1. Assuming we have `x^(2^n)`, compute `x^(2^(n + 1))` by squaring
    //        it.
    //     2. Multiply previously computed values of `x^k` for `k < 2^n` by
    //        `x^(2^n)` to get `x^k` for `k < 2^(n + 1)`.
    // The inner loop in step 2 is fully parallelizable.

    auto res = std::array<decltype(x), N + 1>{};
    res[0] = util::detail::one<decltype(x)>;
    if constexpr (N == 0) return res;

    res[1] = x;
    if constexpr (N == 1) return res;

    // Smallest `K` such that `2^K > N`.
    constexpr auto highest_bit = std::size_t(8*sizeof(std::size_t) - std::countl_zero(N));

    // Compute powers of `x` up to, but not including the highest power of two
    // smaller than `N`.
    for (std::size_t i = 1; i < highest_bit - 1; ++i)
    {
        const std::size_t power_of_two = 1 << i;
        const std::size_t prev_power_of_two = power_of_two >> 1;
        res[power_of_two] = res[prev_power_of_two]*res[prev_power_of_two];
        for (std::size_t j = 1; j < power_of_two; ++j)
            res[power_of_two | j] = res[power_of_two]*res[j];
    }

    // Compute powers of `x` from the highest power of two smaller than `N` up
    // to `N`.
    constexpr std::size_t power_of_two = 1 << (highest_bit - 1);
    constexpr std::size_t prev_power_of_two = power_of_two >> 1;
    res[power_of_two] = res[prev_power_of_two]*res[prev_power_of_two];
    for (std::size_t j = 1; j < N + 1 - power_of_two; ++j)
        res[power_of_two | j] = res[power_of_two]*res[j];

    return res;
}

/**
    @brief Generate binomial coefficients for odd `n` and `k`.

    @tparam order Generate binomial coefficients up to `2*order + 1`

    This function generates the binomial coefficients (2*l + 1, 2*m + 1) using
    a fast recurrence relation based on Pascal's identity.
*/
template <std::size_t order>
[[nodiscard]] constexpr auto
odd_binomial_coefficients() noexcept
{
    auto res = std::array<double, (order + 1)*(order + 2)/2>{};
    auto res_view = zest::TriangleSpan<double, zest::Indexing::zero_based>{res.data(), order + 1};
    res_view[0, 0] = 1.0;
    for (std::size_t l = 1; l <= order; ++l)
    {
        res_view[l, 0] = double(2*l + 1);

        for (std::size_t m = 1; m < l; ++m)
            res_view[l, m] = res_view[l - 1, m - 1] + 2.0*res_view[l - 1, l - m - 1] + res_view[l - 1, m];

        res_view[l, l] = 1.0;
    }
    return res;
}

// Generate the polynomial coefficients for the low-momentum expansion of the
// Lindhard function.
//
// These coefficients are always evaluated at compile time, because we don't
// need runtime control over the truncation of the Lindhard series expansion.
template <std::size_t order>
[[nodiscard]] consteval auto
lindhard_series_coeffs() noexcept
{
    const auto binomial_coeffs = odd_binomial_coefficients<order>();
    const auto powers_of_two = []<std::size_t... I>(std::index_sequence<I...>) {
            return std::array<double, order + 1>{exp2(2*std::int16_t(I) + 2)...};
        }(std::make_index_sequence<order + 1>{});
    const auto denominators = []<std::size_t... I>(std::index_sequence<I...>) {
            return std::array<double, order + 1>{(1.0/double(4*I*I - 1))...};
        }(std::make_index_sequence<order + 1>{});

    auto res = std::array<double, (order + 1)*(order + 2)/2>{};
    const auto res_view = zest::TriangleSpan<double, zest::Indexing::zero_based>{res.data(), order + 1};
    const auto binomial_view = zest::TriangleSpan<const double, zest::Indexing::zero_based>{binomial_coeffs.data(), order + 1};

    for (std::size_t l = 0; l <= order; ++l)
        for (std::size_t m = 0; m <= l; ++m)
            res_view[l, m] = powers_of_two[l - m + 1]*denominators[l - m + 1]*binomial_view[l, m];

    return res;
}

// Evaluate the inner momentum polynomials of the low-momentum Lindhard
// expansion. This gives a set of polynomial coefficients for the powers of
// inverse energy.
template <std::size_t order>
[[nodiscard]] constexpr auto
evaluate_q_series(
    const std::array<double, (order + 1)*(order + 2)/2>& coeffs, double q_norm_sq) noexcept
{
    const std::array<double, order + 1> qpow = powers_of<order>(q_norm_sq);
    const auto coeffs_view = zest::TriangleSpan<const double, zest::Indexing::zero_based>{coeffs.data(), order + 1};
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return Polynomial<double, order>{
            util::inner_product(coeffs_view[I].flatten(), std::span<const double, I + 1>{qpow.begin() + I, I + 1})...
        };
    }(std::make_index_sequence<order + 1>{});
}

// This is the dimensionless part of the Lindhard function. The high momenta
// are dealt with using the standard logarithm expression. For low momenta,
// where catastrophic cancellations may occur, this function uses a Taylor
// polynomial approximation.
[[nodiscard]] constexpr std::complex<double>
lindhard_function(double q_norm, double e_norm, double width_norm) noexcept
{

    const auto e_damped = std::complex<double>{e_norm, width_norm};

    // If `|q^2/e| < eps`, use Taylor series. 
    constexpr double eps = 2.0e-1;
    if (q_norm*q_norm > eps*std::norm(e_damped))
    {
        const std::complex u = e_damped/(2.0*q_norm);
        const double z = 0.5*q_norm;
        const std::complex z_minus = z - u;
        const std::complex z_plus = z + u;

        auto f = [](std::complex<double> z) {
            return (1.0 - z*z)*std::log((z + 1.0)/(z - 1.0)) + 2.0*z;
        };
        return ((f(z_minus) + f(z_plus))/(4.0*q_norm));
    }
    else
    {
        // Order 20 seems to be around what you need for floating point
        // accuracy.
        constexpr std::size_t order = 20;
        static constexpr std::array coeffs = lindhard_series_coeffs<order>();
        const Polynomial<double, order> energy_polynomial = evaluate_q_series<order>(coeffs, q_norm*q_norm);

        const std::complex e_damped_inv_sq = util::intpow<2>(1.0/e_damped);
        const std::complex prefactor = (-util::intpow<2>(q_norm))*e_damped_inv_sq;
        return prefactor*energy_polynomial(e_damped_inv_sq);
    }
}

} // namespace detail

/**
    Electron energy loss spectrum for isotropic electron gas.

    @param fermi_momentum Fermi momentum of the gas.
    @param q Momentum transfer.
    @param e Energy transfer.

    This function gives the electron energy loss spectrum (EELS) for isotropic
    electron gas. The EELS is given by
    \f[
        W(\vec{q}, \omega)
            = \rm{Im}(\varepsilon(\vec{q}, \omega)^{-1})
            = \frac{4\pi}{q^2}\rm{Im}(\chi(\vec{q}, \omega)),
    \f]
    where \f$\varepsilon(\vec{q}, \omega)\f$ is the dielectric function, and
    \f$\chi(\vec{q}, \omega)\f$ ia the electric susceptibility. For isotropic
    three-dimensional electron gas, the susceptibility is given by the Lindhard
    function, with imaginary part
    \f[
        \chi(\vec{q}, \omega)
            = \frac{k_F^3}{8\pi E_F}\frac{1}{p}\begin{cases}
                0,\qquad
                    1 \leq \nu \text{ or } \nu \leq p(p - 2)
                        \text{ or } p(p + 2) \leq \nu,\\
                1 - \frac{1}{4}\left(\frac{\nu}{p} - p\right),\qquad
                    |p(p - 2)| \leq \nu \leq p(p + 2),\\
                \nu,\qquad p < 2 \text{ and } \nu < |p(p - 2)|,
            \end{cases}
    \f]
    where \f$\nu = \omega/k_F\f$ and \f$p = q/E_F\f$ are the energy and
    momentum transfer normalized by the Fermi energy and Fermi momentum,
    respectively.
*/
[[nodiscard]] constexpr double
isotropic_electron_gas_eels(
    QuantityOf<momentum> auto fermi_momentum,
    QuantityOf<momentum> auto q, QuantityOf<energy> auto energy_loss) noexcept
{
    assert(energy_loss >= 0);
    if (q == 0) return 0.0;

    const quantity fermi_energy
        = (util::intpow<2>(1.0*reduced_plank_constant)/(2.0*electron_mass))
            *util::intpow<2>(fermi_momentum);
    const auto physics_prefactor
        = static_cast<double>((speed_of_light_in_vacuum*fermi_momentum/fermi_energy).in(zdm::one));

    constexpr double geometric_prefactor = 1.0/(8.0*std::numbers::pi);
    const double prefactor = geometric_prefactor*physics_prefactor;

    const auto q_norm = static_cast<double>((q/fermi_momentum).in(zdm::one));
    const auto e_norm = static_cast<double>((energy_loss/fermi_energy).in(zdm::one));

    const double inv_q_norm = 1.0/q_norm;

    const double mom_factor_minus = std::fabs(q_norm - e_norm*inv_q_norm);
    const double mom_factor_plus = q_norm + e_norm*inv_q_norm;

    const double inv_q_norm_cb = util::intpow<3>(inv_q_norm);
    const double region_factor = (mom_factor_plus < 2.0) ?
            e_norm : 1.0 - 0.25*util::intpow<2>(mom_factor_minus);
    const double cutoff = (mom_factor_minus < 2.0 && e_norm < 1.0) ?
            1.0 : 0.0;

    return (prefactor*inv_q_norm_cb)*region_factor*cutoff;
}

auto isotropic_electron_gas_eels_momentum_limits(
    QuantityOf<momentum> auto fermi_momentum, QuantityOf<energy> auto energy_loss) noexcept
    -> std::pair<decltype(fermi_momentum), decltype(fermi_momentum)>
{
    const quantity fermi_energy
        = (util::intpow<2>(1.0*reduced_plank_constant)/(2.0*electron_mass))
            *util::intpow<2>(fermi_momentum);

    const auto e_norm = static_cast<double>((energy_loss/fermi_energy).in(zdm::one));
    const double offset = std::sqrt(1.0 + e_norm);
    return std::pair{(-1.0 + offset)*fermi_momentum, (1.0 + offset)*fermi_momentum};
}

auto isotropic_electron_gas_eels_momentum_limits(
    QuantityOf<momentum> auto fermi_momentum, contiguous_quantity_range_of<energy> auto energy_loss) noexcept
    -> std::pair<std::vector<decltype(fermi_momentum)>, std::vector<decltype(fermi_momentum)>>
{
    const quantity fermi_energy
        = (util::intpow<2>(1.0*reduced_plank_constant)/(2.0*electron_mass))
            *util::intpow<2>(fermi_momentum);

    auto res = std::pair{std::vector<decltype(fermi_momentum)>(energy_loss.size()), std::vector<decltype(fermi_momentum)>(energy_loss.size())};
    for (std::size_t i = 0; i < energy_loss.size(); ++i)
    {
        const auto e_norm = static_cast<double>((energy_loss/fermi_energy).in(zdm::one));
        const double offset = std::sqrt(1.0 + e_norm);
        res.first[i] = (-1.0 + offset)*fermi_momentum;
        res.second[i] = (1.0 + offset)*fermi_momentum;
    }
    return res;
}

template <Quantity Mass>
[[nodiscard]] constexpr double
anisotropic_electron_gas_eels(
    QuantityOf<momentum> auto fermi_momentum, std::array<Mass, 3> masses,
    QuantityOf<linear_momentum> auto q, QuantityOf<energy> auto energy_loss) noexcept
{
    assert(energy_loss >= 0);
    const quantity mass_dos = mpu::cbrt(masses[0]*masses[1]*masses[2]);
    const la::Vector<double, 3> scale_factors = {
        std::sqrt(static_cast<double>(mass_dos/masses[0])),
        std::sqrt(static_cast<double>(mass_dos/masses[1])),
        std::sqrt(static_cast<double>(mass_dos/masses[2])),
    };
    const quantity q_scaled = la::scale_by(q, scale_factors);
    const auto rescale = static_cast<double>(la::dot(q, q)/la::dot(q_scaled, q_scaled));

    return rescale*isotropic_electron_gas_eels(fermi_momentum, q_scaled, energy_loss);
}

template <RespType response_type>
class EELSTransformer;

template <>
class EELSTransformer<RespType::iso>
{
public:
    void forward_transform(
        auto&& eels_function, QuantityOf<energy> auto energy_loss,
        QuantityOf<momentum_transfer> auto qmin,
        QuantityOf<momentum_transfer> auto qmax,
        IsotropicLegendreShellSpan<double> expansion)
    {
        assert(energy_loss >= 0);
        assert(qmax > qmin);
        m_legendre_transformer.forward_transform(
            [&](decltype(qmin) q){
                return std::forward<decltype(eels_function)>(eels_function)(energy_loss, q);
            },
            qmin, qmax,
            expansion.flatten());
    };

    [[nodiscard]] IsotropicLegendreShellExpansion<double>
    forward_transform(
        auto&& eels_function, QuantityOf<energy> auto energy_loss,
        QuantityOf<momentum_transfer> auto qmin,
        QuantityOf<momentum_transfer> auto qmax,
        std::size_t order)
    {
        assert(energy_loss >= 0);
        assert(qmax > qmin);
        IsotropicLegendreShellExpansion<double> expansion{order};
        forward_transform(
                std::forward<decltype(eels_function)>(eels_function),
                energy_loss, qmin, qmax, expansion);
        return expansion;
    }

    [[nodiscard]] IsotropicLegendreShellExpansionVector<double>
    forward_transform(
        auto&& eels_function, const contiguous_quantity_range_of<energy> auto& energy_loss,
        const contiguous_quantity_range_of<momentum_transfer> auto& qmin,
        const contiguous_quantity_range_of<momentum_transfer> auto& qmax,
        std::size_t order)
    {
        assert(energy_loss.size() == qmin.size());
        assert(qmin.size() == qmax.size());
        IsotropicLegendreShellExpansionVector<double> expansion{energy_loss.size(), order};
        for (std::size_t i = 0; i < energy_loss.size(); ++i)
            forward_transform(
                    std::forward<decltype(eels_function)>(eels_function),
                    energy_loss[i], qmin[i], qmax[i], expansion[i]);
        return expansion;
    }

    void forward_transform(
        auto&& eels_function, QuantityOf<energy> auto energy_loss,
        QuantityOf<momentum_transfer> auto qmax,
        IsotropicZernikeSpan<double> expansion)
    {
        assert(energy_loss >= 0);
        assert(qmax > 0);
        m_zernike_transformer.forward_transform(
            [&](decltype(qmax) q){
                return std::forward<decltype(eels_function)>(eels_function)(energy_loss, q);
            },
            qmax,
            expansion.flatten());
    };

    [[nodiscard]] IsotropicZernikeExpansion<double>
    forward_transform(
        auto&& eels_function, QuantityOf<energy> auto energy_loss,
        QuantityOf<momentum_transfer> auto qmax,
        std::size_t order)
    {
        assert(energy_loss >= 0);
        assert(qmax > 0);
        IsotropicZernikeExpansion<double> expansion{order};
        forward_transform(
                std::forward<decltype(eels_function)>(eels_function),
                energy_loss, qmax, expansion);
        return expansion;
    }

    [[nodiscard]] IsotropicZernikeExpansionVector<double>
    forward_transform(
        auto&& eels_function, const contiguous_quantity_range_of<energy> auto& energy_loss,
        const contiguous_quantity_range_of<momentum_transfer> auto& qmax,
        std::size_t order)
    {
        assert(energy_loss.size() == qmax.size());
        IsotropicZernikeExpansionVector<double> expansion{energy_loss.size(), order};
        for (std::size_t i = 0; i < energy_loss.size(); ++i)
            forward_transform(
                    std::forward<decltype(eels_function)>(eels_function),
                    energy_loss, qmax, expansion[i]);
        return expansion;
    }

    void backward_transform(
        IsotropicLegendreShellSpan<const double> expansion,
        IsotropicLegendreShellGridSpan<double> values)
    {
        m_legendre_transformer.backward_transform(expansion.flatten(), values.flatten());
    }
private:
    zdm::legendre::Transformer m_legendre_transformer;
    IsotropicZernikeTransformer m_zernike_transformer;
};

template <>
class EELSTransformer<RespType::aniso>
{
public:
    void forward_transform(
        auto&& eels_function, QuantityOf<energy> auto energy_loss,
        QuantityOf<momentum_transfer> auto qmin,
        QuantityOf<momentum_transfer> auto qmax,
        LegendreShellSpan<double> expansion)
    {
        assert(energy_loss >= 0);
        assert(qmax > qmin);
        const std::size_t legendre_order = expansion.extents().first[0];
        const std::size_t sh_order = expansion.extents().second.first;
        m_legendre_transformer.resize(legendre_order);
        std::span nodes = m_legendre_transformer.nodes();
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            const double node = nodes[i];
            auto sfunc = [&](double lon, double colat){

                const quantity q = util::SymmetricUnitInterval::map_to(node, qmin, qmax);
                const quantity q_vec = la::Vector<double, 3>{
                    std::sin(colat)*std::cos(lon),
                    std::sin(colat)*std::sin(lon),
                    std::cos(colat)
                }*q;
                return std::forward<decltype(eels_function)>(eels_function)(energy_loss, q_vec);
            };
            m_sh_transformer.forward_transform(sfunc, m_sh_vector[i]);
        }
        auto flattened_sh
            = m_sh_vector.view_as(zest::DynamicTensorShape<2>{nodes.size(), m_sh_vector[0].size()});
        auto flattened_expansion
            = expansion.view_as(zest::DynamicTensorShape<2>{legendre_order, m_sh_vector[0].size()});
        m_legendre_transformer.forward_transform(flattened_sh, flattened_expansion);
    };

    [[nodiscard]] LegendreShellExpansion<double> forward_transform(
        auto&& eels_function, QuantityOf<energy> auto energy_loss,
        QuantityOf<momentum_transfer> auto qmin,
        QuantityOf<momentum_transfer> auto qmax,
        std::size_t radial_order, std::size_t spherical_order)
    {
        assert(energy_loss >= 0);
        assert(qmax > qmin);
        LegendreShellExpansion<double> expansion{radial_order, spherical_order};
        forward_transform(
                std::forward<decltype(eels_function)>(eels_function),
                energy_loss, qmin, qmax, expansion);
        return expansion;
    }

    void forward_transform(
        auto&& eels_function, QuantityOf<energy> auto energy_loss,
        QuantityOf<momentum_transfer> auto qmax,
        ZernikeSpan<double> expansion)
    {
        assert(energy_loss >= 0);
        assert(qmax > 0);
        m_zernike_transformer.forward_transform(
            [&](double lon, double colat, decltype(qmax) q){
                const quantity q_vec = la::Vector<double, 3>{
                    std::sin(colat)*std::cos(lon),
                    std::sin(colat)*std::sin(lon),
                    std::cos(colat)
                }*q;
                return std::forward<decltype(eels_function)>(eels_function)(energy_loss, q_vec);
            },
            qmax,
            expansion.flatten());
    }

private:
    legendre::GLQTransformer m_legendre_transformer;
    zest::st::SHTransformer<zest::st::Geo> m_sh_transformer;
    SHExpansionVector<double> m_sh_vector;
    ZernikeTransformer m_zernike_transformer;
};

} // namespace zdm
