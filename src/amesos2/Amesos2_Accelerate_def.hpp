// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef AMESOS2_ACCELERATE_DEF_HPP
#define AMESOS2_ACCELERATE_DEF_HPP

#include <Teuchos_ParameterList.hpp>
#include <Teuchos_StandardParameterEntryValidators.hpp>
#include <Teuchos_Tuple.hpp>

#include "Amesos2_SolverCore_def.hpp"
#include "Amesos2_Accelerate_decl.hpp"

namespace Amesos2 {

template <class Matrix, class Vector>
Accelerate<Matrix, Vector>::Accelerate(
    Teuchos::RCP<const Matrix> A,
    Teuchos::RCP<Vector> X,
    Teuchos::RCP<const Vector> B)
    : SolverCore<Amesos2::Accelerate, Matrix, Vector>(A, X, B),
      transFlag_(0),
      is_contiguous_(true),
      use_gather_(true) {}

template <class Matrix, class Vector>
Accelerate<Matrix, Vector>::~Accelerate() = default;

template <class Matrix, class Vector>
bool Accelerate<Matrix, Vector>::single_proc_optimization() const {
  return (this->root_ && (this->matrixA_->getComm()->getSize() == 1) && is_contiguous_);
}

template <class Matrix, class Vector>
int Accelerate<Matrix, Vector>::preOrdering_impl() {
  return 0;
}

template <class Matrix, class Vector>
int Accelerate<Matrix, Vector>::symbolicFactorization_impl() {
  int info = 0;
  if (this->root_) {
    const int n = static_cast<int>(this->globalNumCols_);
    if (single_proc_optimization()) {
      host_ordinal_type_array host_row_ptr_view;
      host_ordinal_type_array host_cols_view;
      this->matrixA_->returnRowPtr_kokkos_view(host_row_ptr_view);
      this->matrixA_->returnColInd_kokkos_view(host_cols_view);
      info = ctx_.symbolic_csr(n, host_row_ptr_view.data(), host_cols_view.data()) == 0 ? 0 : 1;
    } else {
      info = ctx_.symbolic(n, host_col_ptr_view_.data(), host_rows_view_.data()) == 0 ? 0 : 1;
    }
    if (info == 0) {
      this->setNnzLU(ctx_.nnz_lu());
    }
  }
  Teuchos::broadcast(*(this->matrixA_->getComm()), 0, &info);
  TEUCHOS_TEST_FOR_EXCEPTION(
      info > 0, std::runtime_error,
      "Amesos2-Accelerate symbolic factorization failed (info=" + std::to_string(info) + ")");
  return info;
}

template <class Matrix, class Vector>
int Accelerate<Matrix, Vector>::numericFactorization_impl() {
  int info = 0;
  if (this->root_) {
    const bool sp = single_proc_optimization();
    if (sp) {
      this->matrixA_->returnValues_kokkos_view(host_nzvals_view_);
    }
    const accel_dtype* vals = reinterpret_cast<const accel_dtype*>(host_nzvals_view_.data());
    info = (sp ? ctx_.numeric_csr(vals, false) : ctx_.numeric(vals, false)) == 0 ? 0 : 1;
    if (info == 0) {
      this->setNnzLU(ctx_.nnz_lu());
    }
  }
  Teuchos::broadcast(*(this->matrixA_->getComm()), 0, &info);
  TEUCHOS_TEST_FOR_EXCEPTION(
      info > 0, std::runtime_error,
      "Amesos2-Accelerate numeric factorization failed (info=" + std::to_string(info) + ")");
  return info;
}

template <class Matrix, class Vector>
int Accelerate<Matrix, Vector>::solve_impl(
    const Teuchos::Ptr<MultiVecAdapter<Vector>> X,
    const Teuchos::Ptr<const MultiVecAdapter<Vector>> B) const {
  using Teuchos::as;
  int ierr = 0;
  const global_size_type ld_rhs = this->root_ ? X->getGlobalLength() : 0;
  const size_t nrhs = X->getGlobalNumVectors();

  const bool initialize_data = true;
  const bool do_not_initialize_data = false;
  bool bDidAssignX = false;

  if (single_proc_optimization() && nrhs == 1) {
    Util::get_1d_copy_helper_kokkos_view<MultiVecAdapter<Vector>, host_solve_array_t>::do_get(
        initialize_data, B, bValues_, as<size_t>(ld_rhs));
    bDidAssignX = Util::get_1d_copy_helper_kokkos_view<MultiVecAdapter<Vector>, host_solve_array_t>::do_get(
        do_not_initialize_data, X, xValues_, as<size_t>(ld_rhs));
  } else {
    Util::get_1d_copy_helper_kokkos_view<MultiVecAdapter<Vector>, host_solve_array_t>::do_get(
        initialize_data, B, bValues_, as<size_t>(ld_rhs),
        is_contiguous_ ? ROOTED : CONTIGUOUS_AND_ROOTED, this->rowIndexBase_);
    bDidAssignX = Util::get_1d_copy_helper_kokkos_view<MultiVecAdapter<Vector>, host_solve_array_t>::do_get(
        do_not_initialize_data, X, xValues_, as<size_t>(ld_rhs),
        is_contiguous_ ? ROOTED : CONTIGUOUS_AND_ROOTED, this->rowIndexBase_);
  }

  if (this->root_) {
    const accel_dtype* pb = reinterpret_cast<const accel_dtype*>(bValues_.data());
    accel_dtype* px = reinterpret_cast<accel_dtype*>(xValues_.data());
    // Both paths now store A directly in CSC, so transFlag_==0 uses fast non-transposed SparseSolve(fac_).
    const bool use_t = (transFlag_ != 0);
    ierr = ctx_.solve(static_cast<int>(nrhs), pb, static_cast<int>(ld_rhs), px, static_cast<int>(ld_rhs), use_t) == 0 ? 0 : 1;
  }

  if (!bDidAssignX) {
    Util::put_1d_data_helper_kokkos_view<MultiVecAdapter<Vector>, host_solve_array_t>::do_put(
        X, xValues_, as<size_t>(ld_rhs),
        is_contiguous_ ? ROOTED : CONTIGUOUS_AND_ROOTED, this->rowIndexBase_);
  }
  Teuchos::broadcast(*(this->matrixA_->getComm()), 0, &ierr);
  return ierr;
}

template <class Matrix, class Vector>
bool Accelerate<Matrix, Vector>::matrixShapeOK_impl() const {
  return (this->matrixA_->getGlobalNumRows() == this->matrixA_->getGlobalNumCols());
}

template <class Matrix, class Vector>
void Accelerate<Matrix, Vector>::setParameters_impl(
    const Teuchos::RCP<Teuchos::ParameterList>& parameterList) {
  transFlag_ = this->control_.useTranspose_ ? 1 : 0;
  if (parameterList->isParameter("Trans")) {
    auto valid_params = getValidParameters_impl();
    auto validator = valid_params->getEntry("Trans").validator();
    parameterList->getEntry("Trans").setValidator(validator);
    transFlag_ = Teuchos::getIntegralValue<int>(*parameterList, "Trans");
  }
  if (parameterList->isParameter("IsContiguous")) {
    is_contiguous_ = parameterList->get<bool>("IsContiguous");
  }
  if (parameterList->isParameter("UseCustomGather")) {
    use_gather_ = parameterList->get<bool>("UseCustomGather");
  }
}

template <class Matrix, class Vector>
Teuchos::RCP<const Teuchos::ParameterList>
Accelerate<Matrix, Vector>::getValidParameters_impl() const {
  using std::string;
  using Teuchos::setStringToIntegralParameter;
  using Teuchos::tuple;
  static Teuchos::RCP<const Teuchos::ParameterList> valid_params;
  if (is_null(valid_params)) {
    Teuchos::RCP<Teuchos::ParameterList> pl = Teuchos::parameterList();
    pl->set("IsContiguous", true, "Whether GIDs are contiguous");
    pl->set("UseCustomGather", true, "Whether to use custom gather");
    setStringToIntegralParameter<int>(
        "Trans", "NOTRANS", "Solve for the transpose system or not",
        tuple<string>("NOTRANS", "TRANS", "CONJ"),
        tuple<string>("No transpose", "Transpose", "Conjugate transpose"),
        tuple<int>(0, 1, 2), pl.getRawPtr());
    valid_params = pl;
  }
  return valid_params;
}

template <class Matrix, class Vector>
bool Accelerate<Matrix, Vector>::loadA_impl(EPhase current_phase) {
  if (current_phase == SOLVE) return false;
  if (single_proc_optimization()) {
    return true;
  }
  if (this->root_) {
    if (host_nzvals_view_.extent(0) != this->globalNumNonZeros_)
      Kokkos::resize(host_nzvals_view_, this->globalNumNonZeros_);
    if (host_rows_view_.extent(0) != this->globalNumNonZeros_)
      Kokkos::resize(host_rows_view_, this->globalNumNonZeros_);
    if (host_col_ptr_view_.extent(0) != (this->globalNumRows_ + 1))
      Kokkos::resize(host_col_ptr_view_, this->globalNumRows_ + 1);
  }
  local_ordinal_type nnz_ret = -1;
  Util::get_ccs_helper_kokkos_view<
      MatrixAdapter<Matrix>, host_value_type_array, host_ordinal_type_array, host_ordinal_type_array>::
      do_get(this->matrixA_.ptr(), host_nzvals_view_, host_rows_view_, host_col_ptr_view_, nnz_ret,
             is_contiguous_ ? ROOTED : CONTIGUOUS_AND_ROOTED, ARBITRARY, this->rowIndexBase_);
  if (this->root_) {
    TEUCHOS_TEST_FOR_EXCEPTION(
        nnz_ret != Teuchos::as<local_ordinal_type>(this->globalNumNonZeros_),
        std::runtime_error,
        "Amesos2_Accelerate loadA_impl: unexpected nnz");
  }
  return true;
}

template <class Matrix, class Vector>
const char* Accelerate<Matrix, Vector>::name = "Accelerate";

}  // namespace Amesos2

#endif  // AMESOS2_ACCELERATE_DEF_HPP
