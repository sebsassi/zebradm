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

#include <algorithm>
#include <concepts>
#include <span>
#include <vector>

#include <zest/md_array.hpp>
#include <zest/md_span.hpp>
#include <zest/buffer_chain.hpp>
#include <zest/gauss_legendre.hpp>

#include "utility.hpp"

namespace zdm::legendre
{

void legendre_recursion_vec(zest::DynamicMDSpan<double, 2> legendre, std::span<double> x);

void legendre_recursion(std::span<double> legendre, double x);

template <std::floating_point T>
class Recursion
{
public:
    constexpr Recursion() = default;
    constexpr Recursion(T x): m_x{x} {}

    constexpr void init(T x) noexcept
    {
        m_x = x;
        m_second_prev = 0.0;
        m_prev = 0.0;
        m_current = 1.0;
        m_l = 0;
    }

    [[nodiscard]] constexpr T second_prev() const noexcept { return m_second_prev; }
    [[nodiscard]] constexpr T prev() const noexcept { return m_prev; }
    [[nodiscard]] constexpr T current() const noexcept { return m_current; }

    template <std::size_t N = 1>
    constexpr void iterate() noexcept
    {
        for (std::size_t i = 0; i < N; ++i)
        {
            const double inv_l = 1.0/double(m_l + 1);
            const double a = double(2*m_l + 1)*inv_l;
            const double b = double(m_l)*inv_l;
            m_second_prev = m_prev;
            m_prev = m_current;
            m_current = a*m_x*m_prev + b*m_second_prev;
            ++m_l;
        }
    }

    constexpr void iterate(std::size_t n) noexcept
    {
        for (std::size_t i = 0; i < n; ++i)
            iterate<>();
    }

    template <std::size_t N = 1>
    [[nodiscard]] constexpr T next() noexcept
    {
        iterate<N>();
        return m_current;
    }

private:
    T m_x = 0.0;
    T m_second_prev = 0.0;
    T m_prev = 0.0;
    T m_current = 1.0;
    std::size_t m_l = 0;
};

class ArrayRecursion
{
public:
    ArrayRecursion() = default;
    explicit ArrayRecursion(std::size_t size);
    explicit ArrayRecursion(std::span<const double> x);

    [[nodiscard]] std::size_t size() const noexcept
    {
        return m_swap_chain.buffer_size();
    }

    void resize(std::size_t size);
    void init(std::span<const double> x);

    void init(const std::regular_invocable<std::span<double>> auto& f) noexcept
    {
        std::ranges::fill(m_swap_chain.current(), 1.0);
        f(m_x);
        std::ranges::copy(m_x, m_swap_chain.next().begin());
        reset();
    }

    [[nodiscard]] std::span<const double>
    second_prev() const noexcept
    {
        return m_swap_chain.previous<2>();
    }

    [[nodiscard]] std::span<const double>
    prev() const noexcept
    {
        return m_swap_chain.previous<1>();
    }

    [[nodiscard]] std::span<const double>
    current() const noexcept
    {
        return m_swap_chain.current();
    }

    void iterate() noexcept;
    void iterate(std::size_t n) noexcept;
    [[nodiscard]] std::span<const double> next() noexcept;

private:
    void reset() noexcept;

    zest::BufferChain<double, 3, std::dynamic_extent> m_swap_chain;
    std::array<std::vector<double>, 3> m_buffers;
    std::vector<double> m_x;
    std::size_t m_l = 0;
};

class IntegralRecursion
{
public:
    IntegralRecursion() = default;
    explicit IntegralRecursion(std::size_t order);

    [[nodiscard]] std::size_t order() const noexcept { return m_order; }

    void expand(std::size_t order);

    template <typename T>
    void generate(std::span<T> values, T x)
    {
        if (values.size() == 0) return;

        std::size_t lmax = values.size() - 1;
        expand(lmax);

        values[0] = x + 1.0;

        if (lmax == 0) return;
        values[1] = 0.5*(x - 1.0)*(x + 1.0);

        for (std::size_t l = 2; l <= lmax; ++l)
            values[l] = m_a[l]*x*values[l - 1] - m_b[l]*values[l - 2];
    }

private:
    std::vector<double> m_a;
    std::vector<double> m_b;
    std::size_t m_order{};
};

class GLQTransformer
{
public:
    GLQTransformer() = default;
    explicit GLQTransformer(std::size_t order):
        m_glq_nodes(order), m_glq_weights(order), m_order{order}
    {
        zest::gl::gl_nodes_and_weights<zest::gl::UnpackedLayout, zest::gl::GLNodeStyle::cos>(
                m_glq_nodes, m_glq_weights, m_glq_weights.size() & 1);
    }

    [[nodiscard]] std::span<const double> nodes() const noexcept
    {
        return m_glq_nodes;
    }

    void resize(std::size_t order)
    {
        m_glq_nodes.resize(order);
        m_glq_weights.resize(order);
        zest::gl::gl_nodes_and_weights<zest::gl::UnpackedLayout, zest::gl::GLNodeStyle::cos>(
                m_glq_nodes, m_glq_weights, m_glq_weights.size() & 1);
        m_order = order;
    }

    void forward_transform(std::span<const double> values, std::span<double> expansion)
    {
        resize(2*values.size());
        m_recursion.init(m_glq_nodes);
        for (std::size_t n = 0; n < m_order; ++n)
        {
            const auto legendre = m_recursion.current();
            for (std::size_t i = 0; i < m_glq_nodes.size(); ++i)
                expansion[n] += m_glq_weights[i]*values[i]*legendre[i];

            m_recursion.iterate();
        }
    }

    template <std::size_t axis>
    void forward_transform(
        const zest::contiguous_tensor_buffer auto& values,
        zest::contiguous_tensor_buffer auto&& expansion
    )
        requires (zest::shape_rank<decltype(values)> == zest::shape_rank<decltype(expansion)>)
            && (axis < zest::shape_rank<decltype(values)>)
    {
        constexpr std::size_t rank = zest::shape_rank<decltype(values)>;

        assert(
            zdm::util::remove_element<axis>(values.extents())
            == zdm::util::remove_element<axis>(expansion.extents()));

        if constexpr (rank > 3 || (rank == 3 and axis != 1))
        {
            zest::DynamicMDSpan flattened_expansion = flatten_around<axis>(expansion);
            zest::DynamicMDSpan flattened_values = flatten_around<axis>(values);
            forward_transform(flattened_values, flattened_expansion);
        }
        else if constexpr (rank == 3)
        {
            static_assert(axis == 1);
            for (std::size_t i = 0; i < values.extent(0); ++i)
                forward_transform(values[i], expansion[i]);
        }
        else if constexpr (rank == 2)
        {
            if constexpr (axis == 0)
            {
                resize(2*values.extent(0));
                m_recursion.init(m_glq_nodes);
                for (std::size_t n = 0; n < m_order; ++n)
                {
                    const auto legendre = m_recursion.current();
                    auto expansion_n = expansion[n];
                    for (std::size_t i = 0; i < m_glq_nodes.size(); ++i)
                    {
                        auto values_i = values[i];
                        const double weighted_legendre_i = m_glq_weights[i]*legendre[i];
                        for (std::size_t j = 0; j < values.extent(1); ++j)
                            expansion_n[j] += weighted_legendre_i*values_i[j];
                    }

                    m_recursion.iterate();
                }
            }
            else
            {
                for (std::size_t i = 0; i < values.extent(0); ++i)
                    forward_transform(values[i].flatten(), expansion[i].flatten());
            }
        }
        else if constexpr (rank == 1)
            forward_transform(values.flatten(), expansion.flatten());
        else
            return;

    }

    [[nodiscard]] std::vector<double> forward_transform(std::span<const double> values)
    {
        std::vector<double> expansion(2*values.size());
        forward_transform(values, expansion);
        return expansion;
    }

    template <std::size_t axis>
    [[nodiscard]] auto
    forward_transform(const zest::contiguous_tensor_buffer auto& values)
        -> zest::DynamicMDArray<double, zest::shape_rank<decltype(values)>>
        requires (axis < zest::shape_rank<decltype(values)>)
    {
        zest::DynamicMDArray<double, zest::shape_rank<decltype(values)>>
        expansion{replace_element(values.extents(), 2*values.extent(axis))};

        forward_transform(values, std::forward<decltype(expansion)>(expansion));
        return expansion;
    }

    void backward_transform(std::span<const double> expansion, std::span<double> values)
    {
        resize(2*values.size());
        m_recursion.init(m_glq_nodes);
        for (std::size_t n = 0; n < m_order; ++n)
        {
            const auto legendre = m_recursion.current();
            for (std::size_t i = 0; i < m_glq_nodes.size(); ++i)
                values[i] += expansion[n]*legendre[i];

            m_recursion.iterate();
        }
    }

    template <std::size_t axis>
    void backward_transform(
        const zest::contiguous_tensor_buffer auto& expansion,
        zest::contiguous_tensor_buffer auto&& values
    )
        requires (zest::shape_rank<decltype(values)> == zest::shape_rank<decltype(expansion)>)
            && (axis < zest::shape_rank<decltype(values)>)
    {
        constexpr std::size_t rank = zest::shape_rank<decltype(values)>;

        assert(
            zdm::util::remove_element<axis>(values.extents())
            == zdm::util::remove_element<axis>(expansion.extents()));

        if constexpr (rank > 3 || (rank == 3 and axis != 1))
        {
            zest::DynamicMDSpan flattened_expansion = flatten_around<axis>(expansion);
            zest::DynamicMDSpan flattened_values = flatten_around<axis>(values);
            backward_transform(flattened_expansion, flattened_values);
        }
        else if constexpr (rank == 3)
        {
            static_assert(axis == 1);
            for (std::size_t i = 0; i < values.extent(0); ++i)
                backward_transform(expansion[i], values[i]);
        }
        else if constexpr (rank == 2)
        {
            if constexpr (axis == 0)
            {
                resize(2*values.extent(0));
                m_recursion.init(m_glq_nodes);
                for (std::size_t n = 0; n < m_order; ++n)
                {
                    const auto legendre = m_recursion.current();
                    auto expansion_n = expansion[n];
                    for (std::size_t i = 0; i < m_glq_nodes.size(); ++i)
                    {
                        auto values_i = values[i];
                        const double legendre_i = legendre[i];
                        for (std::size_t j = 0; j < values.extent(1); ++j)
                            values_i[j] += legendre_i*expansion_n[j];
                    }

                    m_recursion.iterate();
                }
            }
            else
            {
                for (std::size_t i = 0; i < values.extent(0); ++i)
                    backward_transform(expansion[i].flatten(), values[i].flatten());
            }
        }
        else if constexpr (rank == 1)
            backward_transform(expansion.flatten(), values.flatten());
        else
            return;
    }

    [[nodiscard]] std::vector<double> backward_transform(std::span<const double> expansion)
    {
        std::vector<double> values(expansion.size()/2);
        backward_transform(expansion, values);
        return values;
    }

    template <std::size_t axis>
    [[nodiscard]] auto
    backward_transform(zest::contiguous_tensor_buffer auto& expansion)
        -> zest::DynamicMDArray<double, zest::shape_rank<decltype(expansion)>>
        requires (axis < zest::shape_rank<decltype(expansion)>)
    {
        zest::DynamicMDArray<double, zest::shape_rank<decltype(expansion)>>
        values{replace_element(expansion.extents(), expansion.extent(axis)/2)};

        backward_transform(expansion, values);
        return values;
    }

private:
    ArrayRecursion m_recursion;
    std::vector<double> m_glq_nodes;
    std::vector<double> m_glq_weights;
    std::size_t m_order{};
};

class Transformer
{
public:
    Transformer() = default;
    explicit Transformer(std::size_t order):
        m_transformer{order}, m_grid(order >> 1) {}

    void resize(std::size_t order)
    {
        m_transformer.resize(order);
        m_grid.resize(order >> 1);
    }

    template <zest::representable_as<double> DomainType>
    void forward_transform(
        zest::isotropic_function<DomainType> auto&& func, DomainType begin, DomainType end,
        std::span<double> expansion)
    {
        resize(expansion.size());
        for (std::size_t i = 0; i < m_grid.size(); ++i)
            m_grid[i] = std::forward<decltype(func)>(func)(
                    util::SymmetricUnitInterval::map_to(m_transformer.nodes()[i], begin, end));

        m_transformer.forward_transform(m_grid, expansion);
    }

    void forward_transform(
        zest::isotropic_function<double> auto&& func, std::span<double> expansion)
    {
        resize(expansion.size());
        for (std::size_t i = 0; i < m_grid.size(); ++i)
            m_grid[i] = std::forward<decltype(func)>(func)(m_transformer.nodes()[i]);

        m_transformer.forward_transform(m_grid, expansion);
    }

    template <zest::representable_as<double> DomainType>
    [[nodiscard]] std::vector<double>
    forward_transform(
        zest::isotropic_function<DomainType> auto&& func, DomainType begin, DomainType end,
        std::size_t order)
    {
        std::vector<double> expansion(order);
        forward_transform(std::forward<decltype(func)>(func), begin, end, expansion);
        return expansion;
    }

    template <zest::representable_as<double> DomainType>
    [[nodiscard]] std::vector<double>
    forward_transform(
        zest::isotropic_function<DomainType> auto&& func, std::size_t order)
    {
        std::vector<double> expansion(order);
        forward_transform(std::forward<decltype(func)>(func), expansion);
        return expansion;
    }

    void backward_transform(std::span<const double> expansion, std::span<double> values)
    {
        m_transformer.backward_transform(expansion, values);
    }

    [[nodiscard]] std::vector<double> backward_transform(std::span<const double> expansion)
    {
        return m_transformer.backward_transform(expansion);
    }
private:
    GLQTransformer m_transformer;
    std::vector<double> m_grid;
};

class GridEvaluator
{
public:
    GridEvaluator() = default;
    GridEvaluator(std::size_t grid_size): m_recursion{grid_size} {}

    void evaluate(
        std::span<const double> expansion, std::span<const double> points,
        std::span<double> values)
    {
        assert(points.size() == values.size());
        for (double element : points)
            assert(-1.0 <= element && element <= 1.0);

        // We generate the values in chunks of 256 to maximize cache
        // utilization.
        constexpr std::size_t chunk_size = 256;
        const std::size_t chunk_count = points.size()/chunk_size;

        for (std::size_t i = 0; i < chunk_count; ++i)
        {
            std::span<double, chunk_size>
            chunk{values.data() + i*chunk_size, chunk_size};

            std::span<const double, chunk_size>
            point_chunk{points.data() + i*chunk_size, chunk_size};

            m_recursion.init(point_chunk);

            for (std::size_t n = 0; n < expansion.size(); ++n)
            {
                auto legendre = m_recursion.current();
                for (std::size_t j = 0; j < chunk_size; ++j)
                    chunk[j] += expansion[n]*legendre[j];

                m_recursion.iterate();
            }
        }

        const std::size_t remainder = points.size() - chunk_count*chunk_size;
        std::span<double>
        chunk{values.data() + chunk_count*chunk_size, remainder};

        std::span<const double>
        point_chunk{points.data() + chunk_count*chunk_size, remainder};

        m_recursion.init(point_chunk);

        for (std::size_t n = 0; n < expansion.size(); ++n)
        {
            auto legendre = m_recursion.current();
            for (std::size_t i = 0; i < remainder; ++i)
                chunk[i] += expansion[n]*legendre[i];

            m_recursion.iterate();
        }
    }

    [[nodiscard]] std::vector<double>
    evaluate(std::span<const double> expansion, std::span<const double> points)
    {
        std::vector<double> values(points.size());
        evaluate(expansion, points, values);
        return values;
    }

private:
    ArrayRecursion m_recursion;
};

} // namespace zdm::legendre
