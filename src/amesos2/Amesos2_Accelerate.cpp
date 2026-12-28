// SPDX-License-Identifier: GPL-3.0-or-later
#include "Amesos2_Accelerate_decl.hpp"

#ifdef HAVE_AMESOS2_EXPLICIT_INSTANTIATION

#include "Amesos2_Accelerate_def.hpp"
#include "Amesos2_ExplicitInstantiationHelpers.hpp"
#include "TpetraCore_ETIHelperMacros.h"

namespace Amesos2 {

#ifdef HAVE_AMESOS2_EPETRA
AMESOS2_SOLVER_EPETRA_INST(Accelerate);
#endif

#define AMESOS2_ACCELERATE_LOCAL_INSTANT(S, LO, GO, N) \
  template class Amesos2::Accelerate<Tpetra::CrsMatrix<S, LO, GO, N>, Tpetra::MultiVector<S, LO, GO, N>>;

TPETRA_ETI_MANGLING_TYPEDEFS()

#ifdef HAVE_TPETRA_INST_DOUBLE
#  define AMESOS2_ACCEL_CALL(LO, GO, N) AMESOS2_ACCELERATE_LOCAL_INSTANT(double, LO, GO, N)
TPETRA_INSTANTIATE_LGN(AMESOS2_ACCEL_CALL)
#  undef AMESOS2_ACCEL_CALL
#endif

#ifdef HAVE_TPETRA_INST_COMPLEX_DOUBLE
#  define AMESOS2_ACCEL_CALL_C(LO, GO, N) AMESOS2_ACCELERATE_LOCAL_INSTANT(std::complex<double>, LO, GO, N)
TPETRA_INSTANTIATE_LGN(AMESOS2_ACCEL_CALL_C)
#  undef AMESOS2_ACCEL_CALL_C
#endif

}  // namespace Amesos2

#endif  // HAVE_AMESOS2_EXPLICIT_INSTANTIATION
