#ifndef SPIOX_PAR_BLAS
#define SPIOX_PAR_BLAS

// par_blas.h -- threaded cross products for tall matrices.
// The package keeps BLAS single-threaded (parallelism is at the OpenMP level), so the large n-dimensional cross
// products that run outside OpenMP loops are split here over row blocks, one BLAS call per thread, and the partial
// products summed in a fixed order (deterministic for a given number of threads).

#include <RcppArmadillo.h>
#include <vector>
#include <algorithm>
#include "omp_import.h"

// A^T B for tall A (n x a) and B (n x b); serial below 256 rows per thread.
inline arma::mat par_crossprod(const arma::mat& A, const arma::mat& B, int nth){
  const long n = A.n_rows;
  const int nb = (int) std::max(1L, std::min((long) nth, n / 256));
  if(nb <= 1) return A.t() * B;
  std::vector<arma::mat> part(nb);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nb) schedule(static)
#endif
  for(int t = 0; t < nb; t++){
    const arma::uword r0 = (arma::uword) (n * t / nb), r1 = (arma::uword) (n * (t + 1) / nb) - 1;
    part[t] = A.rows(r0, r1).t() * B.rows(r0, r1);
  }
  for(int t = 1; t < nb; t++) part[0] += part[t];
  return part[0];
}

#endif
