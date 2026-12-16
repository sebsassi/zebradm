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

#include <source_location>
#include <span>
#include <vector>

#include <zest/md_array.hpp>

#include "concepts.hpp"
#include "units.hpp"

#if defined(__GNUC__)
    #define RESTRICT __restrict__
#elif defined(_MSC_VER)
    #define RESTRICT __restrict
#endif

namespace zdm::util
{

template <typename T>
struct Interval
{
    using value_type = T;

    T begin;
    T end;

    [[nodiscard]] constexpr T length() const noexcept { return end - begin; }
    [[nodiscard]] constexpr T midpoint() const noexcept { return 0.5*(end + begin); }

    [[nodiscard]] constexpr auto
    mapping_to(auto interval) noexcept
        requires std::same_as<decltype(interval), Interval<typename decltype(interval)::value_type>>
    {
        const auto slope = interval.length()/length();
        const auto shift = interval.begin - slope*begin;
        return [=](T x) { return shift + slope*x; };
    }

    [[nodiscard]] constexpr auto
    map_to(T x, auto interval)
        requires std::same_as<decltype(interval), Interval<typename decltype(interval)::value_type>>
    {
        return mapping_to(interval)(x);
    }
};

struct UnitInterval
{
    static constexpr double begin = 0.0;
    static constexpr double end = 1.0;

    [[nodiscard]] static constexpr auto
    mapping_to(auto interval) noexcept
    {
        const auto slope = interval.length();
        const auto shift = interval.begin;
        return [=](double x) { return shift + slope*x; };
    }

    [[nodiscard]] constexpr auto
    map_to(double x, auto interval)
        requires std::same_as<decltype(interval), Interval<typename decltype(interval)::value_type>>
    {
        return mapping_to(interval)(x);
    }

    [[nodiscard]] static constexpr auto
    map_to(double x, auto begin, auto end) noexcept -> decltype(begin)
        requires std::same_as<decltype(begin), decltype(end)>
    {
        return mapping_to(Interval{begin, end})(x);
    }
};

struct SymmetricUnitInterval
{
    static constexpr double begin = -1.0;
    static constexpr double end = 1.0;

    [[nodiscard]] static constexpr auto
    mapping_to(auto interval) noexcept
    {
        const auto slope = 0.5*interval.length();
        const auto shift = interval.midpoint;
        return [=](double x) { return shift + slope*x; };
    }

    [[nodiscard]] constexpr auto
    map_to(double x, auto interval)
        requires std::same_as<decltype(interval), Interval<typename decltype(interval)::value_type>>
    {
        return mapping_to(interval)(x);
    }

    [[nodiscard]] static constexpr auto
    map_to(double x, auto begin, auto end) noexcept -> decltype(begin)
        requires std::same_as<decltype(begin), decltype(end)>
    {
        return mapping_to(Interval{begin, end})(x);
    }
};

/**
    @brief Largest even number less than or equal to the input.

    Given a nonnegative integer \f$n \in \mathbb{N}\f$, this function returns
    \f$n\f$ if \f$n\f$ is even and \f$n - 1\f$ if \f$n\f$ is odd.
*/
[[nodiscard]] constexpr std::unsigned_integral auto
even_floor(std::unsigned_integral auto n) noexcept
{
    return n & (~decltype(n){1});
}

template <std::size_t I, typename T, std::size_t N>
    requires (I < N && 0 < N)
[[nodiscard]] constexpr std::array<T, N - 1>
remove_element(const std::array<T, N>& arr)
{
    return zest::concatenate(
            zest::take_first<I>(arr),
            zest::take_last<N - I - 1>(arr));
}

template <std::size_t I, typename T, std::size_t N>
    requires (I < N && 0 < N)
[[nodiscard]] constexpr std::array<T, N>
replace_element(const std::array<T, N>& arr, T replacement)
{
    auto res = arr;
    res[I] = replacement;
    return res;
}

namespace detail
{

template <typename T>
inline constexpr T one;

template <Quantity T>
inline constexpr T one<T> = mpu::one;

template <typename T>
    requires requires { T{1}; }
inline constexpr T one<T> = T{1};

} // namespace detail

/**
    @brief Compute an integer power of the argument.
*/
template <int N>
[[nodiscard]] constexpr auto
intpow(auto x) noexcept
    requires Quantity<decltype(x)> ||
        requires (decltype(x) y) {
            T{1};
            { y*y } -> std::same_as<decltype(x)>;
        }
{
    if constexpr (N < 0) return detail::one<decltype(x)>/intpow<-N>(x);
    else if constexpr (N == 0) return detail::one<decltype(x)>;
    else if constexpr (N == 1) return x;
    else if constexpr (N & 1) return x*intpow<N - 1>(x);
    else return intpow<(N >> 1)>(x*x);
}

/**
    @brief Check whether two spans overlap
*/
template <typename T, typename S>
    requires std::same_as<std::remove_cv_t<T>, std::remove_cv_t<S>>
[[nodiscard]] constexpr bool
have_overlap(std::span<T> a, std::span<S> b) noexcept
{
    const T* a_begin = a.data();
    const T* a_end = a.data() + a.size();
    const T* b_begin = b.data();
    const T* b_end = b.data() + b.size();
    return std::max(a_begin, b_begin) < std::min(a_end, b_end);
}

// multiply `b` to `a`: `a *= b`
template <basic_arithmetic T>
constexpr void mul(std::span<T> a, std::span<const T> b) noexcept
{
    assert(!have_overlap(a, b));
    const std::size_t size = std::min(a.size(), b.size());
    [](T* RESTRICT a, const T* b, std::size_t size) noexcept
    {
        for (std::size_t i = 0; i < size; ++i)
        {
            if constexpr (assignable_basic_arithmetic<T>)
                a[i] *= b[i];
            else
                a[i] = a[i]*b[i];
        }
    }(a.data(), b.data(), size);
}

template <basic_arithmetic T>
constexpr void mul(std::span<T> a, std::span<T> b) noexcept
{
    mul(a, std::span<const T>(b));
}

// multiply `b` to `a`: `a *= b`
template <basic_arithmetic T>
constexpr void mul(std::span<T> a, T b) noexcept
{
    const std::size_t size = a.size();
    [](T* RESTRICT a, T b, std::size_t size) noexcept
    {
        for (std::size_t i = 0; i < size; ++i)
        {
            if constexpr (assignable_basic_arithmetic<T>)
                a[i] *= b;
            else
                a[i] = a[i]*b;
        }
    }(a.data(), b, size);
}

// multiply `b` nd `c` to `a`: `a = b*c`
template <basic_arithmetic T>
constexpr void mul(std::span<T> a, std::span<const T> b, std::span<const T> c) noexcept
{
    assert(!have_overlap(a, b));
    assert(!have_overlap(a, c));
    const std::size_t size = std::min(std::min(a.size(), b.size()), c.size());
    [](T* RESTRICT a, const T* b, const T* c, std::size_t size) noexcept
    {
        for (std::size_t i = 0; i < size; ++i)
            a[i] = b[i]*c[i];
    }(a.data(), b.data(), c.data(), size);
}

template <basic_arithmetic T>
constexpr void mul(std::span<T> a, std::span<T> b, std::span<T> c) noexcept
{
    mul(a, std::span<const T>(b), std::span<const T>(c));
}

// multiply `b*c` to `a`: `a = b*c`
template <basic_arithmetic T>
constexpr void mul(std::span<T> a, T b, std::span<const T> c) noexcept
{
    assert(!have_overlap(a, c));
    const std::size_t size = std::min(a.size(), c.size());
    [](T* RESTRICT a, T b, const T* c, std::size_t size) noexcept
    {
        for (std::size_t i = 0; i < size; ++i)
            a[i] = b*c[i];
    }(a.data(), b, c.data(), size);
}

template <basic_arithmetic T>
constexpr void mul(std::span<T> a, T b, std::span<T> c) noexcept
{
    mul(a, b, std::span<const T>(c));
}
template <basic_arithmetic T>
constexpr void mul(std::span<T> a, std::span<const T> b, T c) noexcept
{
    assert(!have_overlap(a, b));
    const std::size_t size = std::min(a.size(), b.size());
    [](T* RESTRICT a, const T* b, T c, std::size_t size) noexcept
    {
        for (std::size_t i = 0; i < size; ++i)
            a[i] = b[i]*c;
    }(a.data(), b.data(), c, size);
}

template <basic_arithmetic T>
constexpr void mul(std::span<T> a, std::span<T> b, T c) noexcept
{
    mul(a, std::span<const T>(b), c);
}

// multiply `c` and `b` and add to `a`: `a += b*c`
template <basic_arithmetic T>
constexpr void fmadd(std::span<T> a, std::span<const T> b, std::span<const T> c) noexcept
{
    assert(!have_overlap(a, b));
    assert(!have_overlap(a, c));
    const std::size_t size = std::min(std::min(a.size(), b.size()), c.size());
    [](T* RESTRICT a, const T* b, const T* c, std::size_t size) noexcept
    {
        for (std::size_t i = 0; i < size; ++i)
        {
            if constexpr (assignable_basic_arithmetic<T>)
                a[i] += b[i]*c[i];
            else
                a[i] = a[i] + b[i]*c[i];
        }
    }(a.data(), b.data(), c.data(), size);
}

template <basic_arithmetic T>
constexpr void fmadd(std::span<T> a, std::span<T> b, std::span<T> c) noexcept
{
    fmadd(a, std::span<const T>(b), std::span<const T>(c));
}

// multiply `c` and `b` and add to `a`: `a += b*c`
template <basic_arithmetic T>
constexpr void fmadd(std::span<T> a, T b, std::span<const T> c) noexcept
{
    assert(!have_overlap(a, c));
    const std::size_t size = std::min(a.size(), c.size());
    [](T* RESTRICT a, T b, const T* c, std::size_t size) noexcept
    {
        for (std::size_t i = 0; i < size; ++i)
        {
            if constexpr (assignable_basic_arithmetic<T>)
                a[i] += b*c[i];
             else
                a[i] = a[i] + b*c[i];
        }
    }(a.data(), b, c.data(), size);
}

template <basic_arithmetic T>
constexpr void fmadd(std::span<T> a, T b, std::span<T> c) noexcept
{
    fmadd(a, b, std::span<const T>(c));
}

// multiply `d` and `c`, add `b`, and save to `a`: `a = b + c*d`
template <basic_arithmetic T>
constexpr void fmadd(std::span<T> a, T b, T c, std::span<const T> d) noexcept
{
    assert(!have_overlap(a, d));
    const std::size_t size = std::min(a.size(), d.size());
    [](T* RESTRICT a, T b, T c, const T* d, std::size_t size) noexcept
    {
        for (std::size_t i = 0; i < size; ++i)
            a[i] = b + c*d[i];
    }(a.data(), b, c, d.data(), size);
}

template <basic_arithmetic T>
constexpr void fmadd(std::span<T> a, T b, T c, std::span<T> d) noexcept
{
    fmadd(a, b, c, std::span<const T>(d));
}

// multiply `d` and `c`, add `b`, and save to `a`: `a = b + c*d`
template <basic_arithmetic T>
constexpr void
linear_combination(std::span<T> a, T b, std::span<const T> c, T d, std::span<const T> e) noexcept
{
    assert(!have_overlap(a, c));
    assert(!have_overlap(a, c));
    const std::size_t size = std::min(std::min(a.size(), c.size()), e.size());
    [](T* RESTRICT a, T b, const T* c, T d, const T* e, std::size_t size) noexcept
    {
        for (std::size_t i = 0; i < size; ++i)
            a[i] = b*c[i] + d*e[i];
    }(a.data(), b, c.data(), d, e.data(), size);
}

template <basic_arithmetic T, std::size_t extent_a, std::size_t extent_b>
[[nodiscard]] T
inner_product(std::span<const T, extent_a> a, std::span<const T, extent_b> b) noexcept
{
    const std::size_t size = std::min(a.size(), b.size());
    if (size == 0) return T{};

    std::array<T, 16> partial_res{};

    auto i = std::ptrdiff_t(size - 1);

    if (size > 16)
    {
        for (; i > 14; i -= 16)
        {
            partial_res[0] = partial_res[0] + a[std::size_t(i - 0)]*b[std::size_t(i - 0)];
            partial_res[1] = partial_res[1] + a[std::size_t(i - 1)]*b[std::size_t(i - 1)];
            partial_res[2] = partial_res[2] + a[std::size_t(i - 2)]*b[std::size_t(i - 2)];
            partial_res[3] = partial_res[3] + a[std::size_t(i - 3)]*b[std::size_t(i - 3)];
            partial_res[4] = partial_res[4] + a[std::size_t(i - 4)]*b[std::size_t(i - 4)];
            partial_res[5] = partial_res[5] + a[std::size_t(i - 5)]*b[std::size_t(i - 5)];
            partial_res[6] = partial_res[6] + a[std::size_t(i - 6)]*b[std::size_t(i - 6)];
            partial_res[7] = partial_res[7] + a[std::size_t(i - 7)]*b[std::size_t(i - 7)];
            partial_res[8] = partial_res[8] + a[std::size_t(i - 8)]*b[std::size_t(i - 8)];
            partial_res[9] = partial_res[9] + a[std::size_t(i - 9)]*b[std::size_t(i - 9)];
            partial_res[10] = partial_res[10] + a[std::size_t(i - 10)]*b[std::size_t(i - 10)];
            partial_res[11] = partial_res[11] + a[std::size_t(i - 11)]*b[std::size_t(i - 11)];
            partial_res[12] = partial_res[12] + a[std::size_t(i - 12)]*b[std::size_t(i - 12)];
            partial_res[13] = partial_res[13] + a[std::size_t(i - 13)]*b[std::size_t(i - 13)];
            partial_res[14] = partial_res[14] + a[std::size_t(i - 14)]*b[std::size_t(i - 14)];
            partial_res[15] = partial_res[15] + a[std::size_t(i - 15)]*b[std::size_t(i - 15)];
        }

        partial_res[0] = partial_res[0] + partial_res[8];
        partial_res[1] = partial_res[1] + partial_res[9];
        partial_res[2] = partial_res[2] + partial_res[10];
        partial_res[3] = partial_res[3] + partial_res[11];
        partial_res[4] = partial_res[4] + partial_res[12];
        partial_res[5] = partial_res[5] + partial_res[13];
        partial_res[6] = partial_res[6] + partial_res[14];
        partial_res[7] = partial_res[7] + partial_res[15];

        partial_res[0] = partial_res[0] + partial_res[4];
        partial_res[1] = partial_res[1] + partial_res[5];
        partial_res[2] = partial_res[2] + partial_res[6];
        partial_res[3] = partial_res[3] + partial_res[7];

        partial_res[0] = partial_res[0] + partial_res[2];
        partial_res[1] = partial_res[1] + partial_res[3];
    }

    for (; i > 0; i -= 2)
    {
        partial_res[0] = partial_res[0] + a[std::size_t(i - 0)]*b[std::size_t(i - 0)];
        partial_res[1] = partial_res[1] + a[std::size_t(i - 1)]*b[std::size_t(i - 1)];
    }

    if (i == 0)
        return partial_res[0] + partial_res[1] + a[0]*b[0];
    else
        return partial_res[0] + partial_res[1];
}

template <basic_arithmetic T, std::size_t extent_a, std::size_t extent_b>
[[nodiscard]] T
inner_product(std::span<T, extent_a> a, std::span<T, extent_b> b) noexcept
{
    return inner_product(std::span<const T>(a), std::span<const T>(b));
}

template <basic_arithmetic T>
[[nodiscard]] constexpr T
sum(std::span<const T> a) noexcept
{
    const std::size_t size = a.size();
    if (size == 0) return 0.0;

    std::array<T, 16> partial_res{};

    auto i = std::ptrdiff_t(size - 1);

    if (size > 16)
    {
        for (; i > 14; i -= 16)
        {
            partial_res[0] = partial_res[0] + a[std::size_t(i - 0)];
            partial_res[1] = partial_res[1] + a[std::size_t(i - 1)];
            partial_res[2] = partial_res[2] + a[std::size_t(i - 2)];
            partial_res[3] = partial_res[3] + a[std::size_t(i - 3)];
            partial_res[4] = partial_res[4] + a[std::size_t(i - 4)];
            partial_res[5] = partial_res[5] + a[std::size_t(i - 5)];
            partial_res[6] = partial_res[6] + a[std::size_t(i - 6)];
            partial_res[7] = partial_res[7] + a[std::size_t(i - 7)];
            partial_res[8] = partial_res[8] + a[std::size_t(i - 8)];
            partial_res[9] = partial_res[9] + a[std::size_t(i - 9)];
            partial_res[10] = partial_res[10] + a[std::size_t(i - 10)];
            partial_res[11] = partial_res[11] + a[std::size_t(i - 11)];
            partial_res[12] = partial_res[12] + a[std::size_t(i - 12)];
            partial_res[13] = partial_res[13] + a[std::size_t(i - 13)];
            partial_res[14] = partial_res[14] + a[std::size_t(i - 14)];
            partial_res[15] = partial_res[15] + a[std::size_t(i - 15)];
        }

        partial_res[0] = partial_res[0] + partial_res[8];
        partial_res[1] = partial_res[1] + partial_res[9];
        partial_res[2] = partial_res[2] + partial_res[10];
        partial_res[3] = partial_res[3] + partial_res[11];
        partial_res[4] = partial_res[4] + partial_res[12];
        partial_res[5] = partial_res[5] + partial_res[13];
        partial_res[6] = partial_res[6] + partial_res[14];
        partial_res[7] = partial_res[7] + partial_res[15];

        partial_res[0] = partial_res[0] + partial_res[4];
        partial_res[1] = partial_res[1] + partial_res[5];
        partial_res[2] = partial_res[2] + partial_res[6];
        partial_res[3] = partial_res[3] + partial_res[7];

        partial_res[0] = partial_res[0] + partial_res[2];
        partial_res[1] = partial_res[1] + partial_res[3];
    }

    for (; i > 0; i -= 2)
    {
        partial_res[0] = partial_res[0] + a[std::size_t(i - 0)];
        partial_res[1] = partial_res[1] + a[std::size_t(i - 1)];
    }


    if (i == 0)
        return partial_res[0] + partial_res[1] + a[0];
    else
        return partial_res[0] + partial_res[1];
}

template <basic_arithmetic T>
[[nodiscard]] constexpr T
sum(std::span<T> a) noexcept
{
    return sum(std::span<const T>(a));
}

template <Quantity Q1, Quantity Q2>
auto mul_inplace(std::span<Q1> a, std::span<const Q2> b) noexcept
{
    using ResultQuantity = decltype(a[0]*b[0]);
    std::span<ResultQuantity> res(reinterpret_cast<ResultQuantity*>(a.data()), a.size());
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        res[i] = a[i]*b[i];
    return res;
}

[[nodiscard]] std::string format_error(
    std::string_view error_type, const std::source_location& location, std::string_view message);

/**
    @brief Create an evenly spaced interval of real numbers.

    @tparam T Type of elements of the interval.

    @param interval Destination buffer for interval.
    @param start Starting value of the interval.
    @param end End value of the interval.
*/
template <zest::representable_as<double> T>
constexpr void
linspace(std::span<T>& interval, T start, T stop) noexcept
{
    if (interval.size() == 0) return;
    if (interval.size() == 1)
    {
        interval.front() = start;
        return;
    }

    std::span<double>
    interval_values{reinterpret_cast<double*>(interval.data()), interval.size()};

    const double step
        = (std::bit_cast<double>(stop) - std::bit_cast<double>(start))
            /double(interval_values.size() - 1);
    for (std::size_t i = 0; i < interval_values.size(); ++i)
        interval_values[i] = std::bit_cast<double>(start) + double(i)*step;

    interval.back() = stop;
}

/**
    @brief Create an evenly spaced interval of real numbers.

    @tparam T Type of elements of the interval.

    @param interval Destination buffer for interval.
    @param start Starting value of the interval.
    @param end End value of the interval.
*/
template <zest::representable_as<double> T>
[[nodiscard]] std::vector<T>
linspace(T start, T stop, std::size_t count)
{
    std::vector<T> res(count);
    linspace(std::span<T>(res), start, stop);
    return res;
}

} // namespace zdm::util
