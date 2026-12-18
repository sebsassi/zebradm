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

#include <print>

#include "electron_structure.hpp"

namespace
{

bool is_close(std::complex<double> a, std::complex<double> b, double tol)
{
    const double abs_diff = std::abs(a - b);
    const double abs_a = std::abs(a);
    const double abs_b = std::abs(b);
    if (abs_a == 0.0 && abs_b == 0.0)
        return true;
    else if (abs_a == 0.0 || abs_b == 0.0)
        return std::max(abs_a, abs_b) < tol;
    else
        return abs_diff/std::min(abs_a, abs_b) < tol;
}

bool test_lindhard_function_is_correct()
{
    static constexpr const std::array<double, 4> widths = {0.01, 0.1, 0.5, 1.0};
    static constexpr const std::array<double, 3> e_norms = {0.01, 0.2, 1.0};
    static constexpr const std::array<double, 4> q_norms = {1.0e-5, 0.01, 0.1, 1.0};

    // Reference values computed at 100-digit precision.
    static constexpr std::array<std::complex<double>, widths.size()*e_norms.size()*q_norms.size()> reference = {
        std::complex<double>{-5.357985222568286549e-02, 3.535700495266737146e-04},
        std::complex<double>{1.655892733069854739e-01, 2.719311354774817135e-05},
        std::complex<double>{9.245107912148527174e-02, 5.031065917739745131e-06},
        std::complex<double>{-2.097947229317214113e-01, 3.074259115543981347e-01},

        std::complex<double>{1.650333178734061101e-01, 2.718866444480171063e-02},
        std::complex<double>{9.242667792434917928e-02, 5.031001090093195280e-03},
        std::complex<double>{-5.132365442667496946e-01, 2.741103283931001482e-03},
        std::complex<double>{1.092899161896719734e-01, 2.672717782265797704e-01},

        std::complex<double>{9.001017541266762012e-02, 5.024565257329459411e-02},
        std::complex<double>{-5.001333253184698791e-01, 2.667413375159462417e-06},
        std::complex<double>{-5.570132046029705464e-01, 1.283715957422937488e-02},
        std::complex<double>{-1.481927659849572310e-01, 4.208407836387877965e-01},


        std::complex<double>{-5.357985222568286549e-02, 3.535700495266737146e-04},
        std::complex<double>{1.655892733069854739e-01, 2.719311354774817135e-05},
        std::complex<double>{9.245107912148527174e-02, 5.031065917739745131e-06},
        std::complex<double>{-2.097947229317214113e-01, 3.074259115543981347e-01},

        std::complex<double>{1.650333178734061101e-01, 2.718866444480171063e-02},
        std::complex<double>{9.242667792434917928e-02, 5.031001090093195280e-03},
        std::complex<double>{-5.132365442667496946e-01, 2.741103283931001482e-03},
        std::complex<double>{1.092899161896719734e-01, 2.672717782265797704e-01},

        std::complex<double>{9.001017541266762012e-02, 5.024565257329459411e-02},
        std::complex<double>{-5.001333253184698791e-01, 2.667413375159462417e-06},
        std::complex<double>{-5.570132046029705464e-01, 1.283715957422937488e-02},
        std::complex<double>{-1.481927659849572310e-01, 4.208407836387877965e-01},


        std::complex<double>{-5.357985222568286549e-02, 3.535700495266737146e-04},
        std::complex<double>{1.655892733069854739e-01, 2.719311354774817135e-05},
        std::complex<double>{9.245107912148527174e-02, 5.031065917739745131e-06},
        std::complex<double>{-2.097947229317214113e-01, 3.074259115543981347e-01},

        std::complex<double>{1.650333178734061101e-01, 2.718866444480171063e-02},
        std::complex<double>{9.242667792434917928e-02, 5.031001090093195280e-03},
        std::complex<double>{-5.132365442667496946e-01, 2.741103283931001482e-03},
        std::complex<double>{1.092899161896719734e-01, 2.672717782265797704e-01},

        std::complex<double>{9.001017541266762012e-02, 5.024565257329459411e-02},
        std::complex<double>{-5.001333253184698791e-01, 2.667413375159462417e-06},
        std::complex<double>{-5.570132046029705464e-01, 1.283715957422937488e-02},
        std::complex<double>{-1.481927659849572310e-01, 4.208407836387877965e-01},


        std::complex<double>{-5.357985222568286549e-02, 3.535700495266737146e-04},
        std::complex<double>{1.655892733069854739e-01, 2.719311354774817135e-05},
        std::complex<double>{9.245107912148527174e-02, 5.031065917739745131e-06},
        std::complex<double>{-2.097947229317214113e-01, 3.074259115543981347e-01},

        std::complex<double>{1.650333178734061101e-01, 2.718866444480171063e-02},
        std::complex<double>{9.242667792434917928e-02, 5.031001090093195280e-03},
        std::complex<double>{-5.132365442667496946e-01, 2.741103283931001482e-03},
        std::complex<double>{1.092899161896719734e-01, 2.672717782265797704e-01},

        std::complex<double>{9.001017541266762012e-02, 5.024565257329459411e-02},
        std::complex<double>{-5.001333253184698791e-01, 2.667413375159462417e-06},
        std::complex<double>{-5.570132046029705464e-01, 1.283715957422937488e-02},
        std::complex<double>{-1.481927659849572310e-01, 4.208407836387877965e-01},
    };

    std::array<std::complex<double>, reference.size()> values = {};
    zest::MDSpan<std::complex<double>, widths.size(), e_norms.size(), q_norms.size()> values_view{values.data()};

    for (std::size_t i = 0; i < widths.size(); ++i)
        for (std::size_t j = 0; j < e_norms.size(); ++j)
            for (std::size_t k = 0; k < q_norms.size(); ++k)
                values_view[i, j, k] = zdm::detail::lindhard_function(q_norms[k], e_norms[j], widths[i]);

    zest::MDSpan<const std::complex<double>, widths.size(), e_norms.size(), q_norms.size()> reference_view{reference.data()};

    constexpr double tol = 1.0e-14;
    bool success = true;
    for (std::size_t i = 0; i < widths.size(); ++i)
        for (std::size_t j = 0; j < e_norms.size(); ++j)
            for (std::size_t k = 0; k < q_norms.size(); ++k)
                success = success && is_close(values_view[i, j, k], reference_view[i, j, k], tol);

    if (!success)
    {
        for (std::size_t i = 0; i < widths.size(); ++i)
            for (std::size_t j = 0; j < e_norms.size(); ++j)
                for (std::size_t k = 0; k < q_norms.size(); ++k)
                    std::println(
                        "{}, {}, {}: {:.16e}{:+.16e}i, {:.16e}{:+.16e}i",
                        i, j, k,
                        values_view[i, j, k].real(), values_view[i, j, k].imag(),
                        reference_view[i, j, k].real(), reference_view[i, j, k].imag());
    }

    return success;
}

} // namespace

int main()
{
    assert(test_lindhard_function_is_correct());
}
