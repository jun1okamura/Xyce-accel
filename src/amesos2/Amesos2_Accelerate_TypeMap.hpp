// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef AMESOS2_ACCELERATE_TYPEMAP_HPP
#define AMESOS2_ACCELERATE_TYPEMAP_HPP

#include <complex>
#include "Amesos2_TypeMap.hpp"

namespace Amesos2 {

template <class, class> class Accelerate;

template <>
struct TypeMap<Accelerate, double> {
  typedef double type;
  typedef double dtype;
};

#ifdef HAVE_TEUCHOS_COMPLEX
template <>
struct TypeMap<Accelerate, std::complex<double>> {
  typedef std::complex<double> type;
  typedef std::complex<double> dtype;
};

template <>
struct TypeMap<Accelerate, Kokkos::complex<double>> {
  typedef std::complex<double> type;
  typedef std::complex<double> dtype;
};
#endif

}  // namespace Amesos2

#endif  // AMESOS2_ACCELERATE_TYPEMAP_HPP
