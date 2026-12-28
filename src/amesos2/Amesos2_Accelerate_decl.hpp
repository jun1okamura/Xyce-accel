// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef AMESOS2_ACCELERATE_DECL_HPP
#define AMESOS2_ACCELERATE_DECL_HPP

#include "Amesos2_SolverTraits.hpp"
#include "Amesos2_SolverCore.hpp"
#include "Amesos2_Accelerate_TypeMap.hpp"
#include "/Users/okamura/Dropbox/EDA/zyce-accel/src/accelerate_amesos2_ctx.hpp"

namespace Amesos2 {

template <class Matrix, class Vector>
class Accelerate : public SolverCore<Amesos2::Accelerate, Matrix, Vector> {
  friend class SolverCore<Amesos2::Accelerate, Matrix, Vector>;

 public:
  static const char* name;

  typedef Accelerate<Matrix, Vector> type;
  typedef SolverCore<Amesos2::Accelerate, Matrix, Vector> super_type;

  typedef typename super_type::scalar_type scalar_type;
  typedef typename super_type::local_ordinal_type local_ordinal_type;
  typedef typename super_type::global_ordinal_type global_ordinal_type;
  typedef typename super_type::global_size_type global_size_type;

  typedef TypeMap<Amesos2::Accelerate, scalar_type> type_map;
  typedef typename type_map::type accel_type;
  typedef typename type_map::dtype accel_dtype;

  typedef Matrix matrix_type;
  typedef MatrixAdapter<matrix_type> matrix_adapter_type;

  Accelerate(Teuchos::RCP<const Matrix> A,
             Teuchos::RCP<Vector> X,
             Teuchos::RCP<const Vector> B);
  ~Accelerate();

 private:
  bool single_proc_optimization() const;
  int preOrdering_impl();
  int symbolicFactorization_impl();
  int numericFactorization_impl();
  int solve_impl(const Teuchos::Ptr<MultiVecAdapter<Vector>> X,
                 const Teuchos::Ptr<const MultiVecAdapter<Vector>> B) const;
  bool matrixShapeOK_impl() const;
  void setParameters_impl(const Teuchos::RCP<Teuchos::ParameterList>& parameterList);
  Teuchos::RCP<const Teuchos::ParameterList> getValidParameters_impl() const;
  bool loadA_impl(EPhase current_phase);

  mutable zyce_accel::AccelerateLUCtx<accel_dtype> ctx_;

  typedef Kokkos::DefaultHostExecutionSpace HostSpaceType;
  typedef Kokkos::View<local_ordinal_type*, HostSpaceType> host_ordinal_type_array;
  typedef Kokkos::View<accel_type*, HostSpaceType> host_value_type_array;
  typedef Kokkos::View<accel_type**, Kokkos::LayoutLeft, HostSpaceType> host_solve_array_t;

  host_value_type_array host_nzvals_view_;
  host_ordinal_type_array host_rows_view_;
  host_ordinal_type_array host_col_ptr_view_;

  mutable host_solve_array_t xValues_;
  mutable host_solve_array_t bValues_;

  int transFlag_;
  bool is_contiguous_;
  bool use_gather_;
};

template <>
struct solver_traits<Accelerate> {
#ifdef HAVE_TEUCHOS_COMPLEX
  typedef Meta::make_list3<double, Kokkos::complex<double>, std::complex<double>> supported_scalars;
#else
  typedef Meta::make_list1<double> supported_scalars;
#endif
};

template <typename Scalar, typename LocalOrdinal, typename ExecutionSpace>
struct solver_supports_matrix<Accelerate, KokkosSparse::CrsMatrix<Scalar, LocalOrdinal, ExecutionSpace>> {
  static const bool value = false;
};

}  // namespace Amesos2

#endif  // AMESOS2_ACCELERATE_DECL_HPP
