// cluster.cpp -- outcome clusters sharing the covariance parameters theta (MCMC, latent and response models, Sigma sampled).
//
// Outcome j uses theta_{z_j}, z_j in {0..J-1}.
//   J = q : off (the original per-outcome sampler runs; this file is not used).
//   J < q : labels sampled; cluster weights ~ Dirichlet(e0/J) integrated out, P(z_j = c | z_-j) ~ n_{c,-j} + e0/J.
// theta_c prior: uniform on the package bounds (as for per-outcome theta); proposals are RAM random walks on the
// transformed scale of par_huvtransf_fwd. Empty clusters draw theta_c from the prior.
//
// Two modes:
//   shared (clu_step): every sampled theta element is shared within a cluster; cluster c holds one Vecchia factor
//     clu_dg[c], one build per proposal.
//   alpha separate (clu_step_sep): response model with alpha sampled. alpha (nugget proportion, tied to the SNR) stays
//     per outcome and only the other sampled elements (phi, nu) are shared. Cluster c holds a tridiagonal cache of its
//     parent correlation blocks (alpha_cache.h): one cache build per theta_c proposal, then each outcome's factor at its
//     own alpha_j in O(n m^2) without new correlation blocks or factorisations; alpha_j moves cost the same.
//
//   alpha only (clu_alpha_only): alpha is the only sampled element (response model), with or without n_clusters
//     (nothing is then shared: phi and nu are fixed, so n_clusters is ignored). The alpha-separate machinery runs with
//     fixed groups of outcomes that share their spatial parameters, one cache per group built once, so every theta
//     update is a fast alpha move; nothing is reported as clusters.
//
// Sigma ~ IW(q, I) is integrated out of every step (as in upd_theta_collapsed). With D = W (latent) or D = Y - XB
// (response), V = [H_1 d_1, ..., H_q d_q] (H_j the factor of outcome j) and
//     p(D | theta, z) ~ prod_j |det H_j| * |I + V^T V|^{-(n+q)/2}.
//   theta_c | z, D: one proposal per cluster; only the columns of V and rows/columns of I + V^T V of its members change.
//   Shared mode, response model with B sampled: as in upd_theta_collapsed, the members' coefficients B_M are
//     integrated out too (flat prior), and drawn right after the accept/reject from p(B_M | theta, z, B_-M, Y). With M
//     the members of cluster c (m of them) and Z = [H_c X, V_-M], Sigma_{M|-M} ~ IW(q, I_m) and the regression of
//     H_c Y_M on Z give
//       log target = m/2 logdet(H_c^T H_c) - m/2 log|Lambda_n| - (q+n-p)/2 log|I_m + S|,
//       Lambda_n = Z^T Z + diag(0_p, I_{q-m}),  S = Yt^T Yt - Yt^T Z Lambda_n^-1 Z^T Yt,  Yt = H_c Y_M,
//     which is upd_theta_collapsed's target when m = 1 (checked against numerical integration over B_M). This needs
//     the members to share H_c, so in the alpha-separate mode B is held fixed in the theta_c step and each beta_j is
//     integrated out of (and then drawn after) its alpha_j step instead.
//   z | theta, D: Gibbs over the J existing clusters (no builds), using the Schur complement of I + V^T V.
// The per-outcome DagGPs (daggps) used elsewhere (B and W steps, missing-data imputation) are kept as copies of their
// cluster's factor (shared mode) or rebuilt from the cluster cache at the outcome's alpha (alpha-separate mode).

#include "spiox.h"
#include "par_blas.h"

namespace {
// Deterministic k-means on the columns of F (features x outcomes): start from J equal-size groups along the
// first feature, then Lloyd iterations. Uses no random numbers.
arma::uvec clu_kmeans(const arma::mat& F, int J){
  const int q = F.n_cols;
  arma::uvec ord = arma::sort_index(arma::vec(F.row(0).t()));
  arma::uvec z(q);
  for(int r = 0; r < q; r++) z(ord(r)) = (arma::uword) std::min(J - 1, (int) std::floor((double) r * J / q));
  arma::mat C(F.n_rows, J);
  for(int iter = 0; iter < 100; iter++){
    arma::uvec cnt(J, arma::fill::zeros); C.zeros();
    for(int j = 0; j < q; j++){ C.col(z(j)) += F.col(j); cnt(z(j))++; }
    for(int c = 0; c < J; c++) if(cnt(c) > 0) C.col(c) /= (double) cnt(c);
    bool changed = false;
    for(int j = 0; j < q; j++){
      arma::uword best = z(j);
      double bd = arma::accu(arma::square(F.col(j) - C.col(best)));
      for(int c = 0; c < J; c++){
        if(cnt(c) == 0) continue;
        const double d = arma::accu(arma::square(F.col(j) - C.col(c)));
        if(d < bd - 1e-12){ bd = d; best = c; }
      }
      if(best != z(j)){ z(j) = best; changed = true; }
    }
    if(!changed) break;
  }
  return z;
}
  
  double logdet_spd(const arma::mat& A){
    arma::mat L;
    if(!arma::chol(L, arma::symmatu(A), "lower")) return arma::datum::nan;
    return 2.0 * arma::accu(arma::log(L.diag()));
  }
  
  // equal spatial parameters (phi, sigmasq, nu): rows 0-2 of a theta column
  bool same_spatial(const arma::vec& a, const arma::vec& b){
    return a(0) == b(0) && a(1) == b(1) && a(2) == b(2);
  }
  
  // categorical draw from unnormalised log weights
  arma::uword draw_categorical(const arma::vec& lp){
    arma::vec w = arma::exp(lp - lp.max());
    double u = R::unif_rand() * arma::accu(w), cs = 0.0;
    for(arma::uword c = 0; c < w.n_elem; c++){ cs += w(c); if(u <= cs) return c; }
    return w.n_elem - 1;
  }

// (G_{-j,-j})^-1 from Gi = G^-1, embedded in q x q with zero row and column j. O(q^2).
arma::mat ginv_drop(const arma::mat& Gi, arma::uword j){
  arma::mat K = Gi - (Gi.col(j) * Gi.row(j)) / Gi(j, j);
  K.row(j).zeros();
  K.col(j).zeros();
  return K;
}

// Gi <- G^-1 after row and column j of G become a (a(j) the new diagonal); K = ginv_drop(Gi, j) taken before. O(q^2).
void ginv_replace(arma::mat& Gi, const arma::mat& K, arma::uword j, const arma::vec& a){
  arma::vec b = a;
  b(j) = 0.0;
  const arma::vec Kb = K * b;                         // Kb(j) = 0
  const double s = a(j) - arma::dot(b, Kb);           // Schur complement of G_{-j,-j}, >= 1 for G = I + V^T V
  Gi = K + (Kb * Kb.t()) / s;
  Gi.col(j) = -Kb / s;
  Gi.row(j) = -Kb.t() / s;
  Gi(j, j) = 1.0 / s;
}

// Gibbs sweep over the labels with Sigma integrated out (both modes). Vc[c] holds every outcome's column under cluster
// c's factor (members: their current V column) and ldc(c, j) the matching log det(H^T H). G = I + V^T V must be current
// on entry; z, V and G are updated in place when a label moves. The cross products come from P_c = V^T Vc[c] (one
// threaded product per cluster, then one row refreshed per move) and the Schur complements of G_{-j,-j} from G^-1, so
// no Cholesky and no pass over V is needed per outcome. Returns the outcomes that moved.
std::vector<unsigned int> label_sweep(arma::uvec& z, arma::mat& V, arma::mat& G, const std::vector<arma::mat>& Vc,
                                      const arma::mat& ldc, double a_n, double e0, int nth){
  const int J = Vc.size();
  const unsigned int q = V.n_cols;
  std::vector<arma::mat> P(J);
  arma::mat nv(J, q);
  for(int c = 0; c < J; c++){
    P[c] = par_crossprod(V, Vc[c], nth);
    nv.row(c) = arma::sum(arma::square(Vc[c]), 0);
  }
  arma::mat Gi = arma::inv_sympd(arma::symmatu(G));
  arma::vec cnt(J, arma::fill::zeros);
  for(unsigned int j = 0; j < q; j++) cnt(z(j)) += 1.0;
  const double a0 = e0 / J;
  std::vector<unsigned int> moved;
  arma::mat Bc(q, J);
  for(unsigned int j = 0; j < q; j++){
    const arma::mat K = ginv_drop(Gi, j);
    for(int c = 0; c < J; c++){ Bc.col(c) = P[c].col(j); Bc(j, c) = 0.0; }
    const arma::mat KB = K * Bc;
    cnt(z(j)) -= 1.0;
    arma::vec lp(J);
    for(int c = 0; c < J; c++){
      const double s = 1.0 + nv(c, j) - arma::dot(Bc.col(c), KB.col(c));
      lp(c) = 0.5 * ldc(c, j) - a_n * std::log(s) + std::log(cnt(c) + a0);
      if(!std::isfinite(lp(c))) lp(c) = -arma::datum::inf;
    }
    const arma::uword znew = draw_categorical(lp);
    cnt(znew) += 1.0;
    if(znew != z(j)){
      z(j) = znew;
      V.col(j) = Vc[znew].col(j);
      arma::vec a = P[znew].col(j);                    // V_k^T v for k != j (those columns are unchanged)
      a(j) = 1.0 + nv(znew, j);
      G.col(j) = a;
      G.row(j) = a.t();
      ginv_replace(Gi, K, j, a);
      const arma::mat vj = V.col(j);
      for(int c = 0; c < J; c++) P[c].row(j) = par_crossprod(vj, Vc[c], nth);
      moved.push_back(j);
    }
  }
  return moved;
}

// dst <- the factor values of src. Both use the same DAG, so the structure (DAG fields, CSR and CSC patterns) is
// already in place and only the values are copied; falls back to a full copy otherwise.
void copy_factor_values(DagGP& dst, const DagGP& src){
  if(&dst == &src) return;
  if(dst.nr != src.nr || dst.csr_v.size() != src.csr_v.size() || dst.csr_hd.size() != src.csr_hd.size() ||
     dst.H_eigen.nonZeros() != src.H_eigen.nonZeros() || dst.h.n_elem != src.h.n_elem ||
     dst.hrows.n_elem != src.hrows.n_elem){
    dst = src;
    return;
  }
  dst.theta = src.theta;
  dst.precision_logdeterminant = src.precision_logdeterminant;
  dst.sqrtR = src.sqrtR;
  for(int i = 0; i < src.nr; i++){ dst.h(i) = src.h(i); dst.hrows(i) = src.hrows(i); }
  dst.csr_v = src.csr_v;
  dst.csr_hd = src.csr_hd;
  std::copy(src.H_eigen.valuePtr(), src.H_eigen.valuePtr() + src.H_eigen.nonZeros(), dst.H_eigen.valuePtr());
  dst.op_version = src.op_version;                    // copies keep the stamp (equal values)
}
}

void SpIOX::clu_sync_theta(){
  for(unsigned int j = 0; j < q; j++){
    const double a = theta(3, j);
    theta.col(j) = clu_theta.col(clu_z(j));
    if(clu_alpha_sep) theta(3, j) = a;            // alpha stays per outcome
  }
}

// Called by spiox_latent / spiox_response: switches clusters on when 0 < n_clusters < q.
void SpIOX::clu_setup(int n_clusters, const Rcpp::Nullable<Rcpp::IntegerVector>& cluster_start, double e0, bool sample_Sigma){
  // alpha the only sampled element (response model): nothing to share, so with or without clusters its moves use
  // cached factorisations (no Vecchia rebuilds)
  if(latent_model == 0 && sample_Sigma && alpha_sampling && which_theta_elem.n_elem == 1 &&
     !(clu_share_alpha && n_clusters > 0 && n_clusters < (int) q)){
    if(n_clusters > 0 && n_clusters < (int) q)
      Rcpp::warning("n_clusters ignored: alpha is the only sampled theta element, and it stays per outcome.");
    clu_alpha_only();
    return;
  }
  if(n_clusters <= 0 || n_clusters >= (int) q) return;
  if(!sample_Sigma) Rcpp::stop("n_clusters < q requires sample_Sigma = TRUE.");
  arma::uvec z0;
  if(cluster_start.isNotNull()){
    Rcpp::IntegerVector cs(cluster_start);
    if(cs.size() != (int) q) Rcpp::stop("cluster_start must have one label per outcome.");
    z0.set_size(q);
    for(unsigned int j = 0; j < q; j++) z0(j) = (arma::uword) (cs[j] - 1);
  }
  clu_init(n_clusters, z0, e0);
}

void SpIOX::clu_add_output(Rcpp::List& out, const arma::umat& clusters) const {
  if(!clu_on) return;
  if(!clu_report){                                              // alpha-only fast path, no clusters
    out.push_back(clu_alpha_counts, "alpha_counts");            // q x 2: alpha_j proposals, acceptances
    return;
  }
  out.push_back(clusters, "clusters");                          // q x mcmc labels in 1..J
  out.push_back(clu_theta, "cluster_theta");                    // 4 x J at the last iteration
  out.push_back(clu_counts, "cluster_theta_counts");            // J x 2: proposals, acceptances
  out.push_back((double) clu_label_moves, "cluster_label_moves");
  if(clu_alpha_sep) out.push_back(clu_alpha_counts, "cluster_alpha_counts");   // q x 2: alpha_j proposals, acceptances
}

void SpIOX::clu_init(int J, const arma::uvec& z_start, double e0){
  if(J < 1 || J > (int) q) Rcpp::stop("n_clusters must be in 1..q.");
  clu_on = true; clu_J = J; clu_e0 = e0; clu_sample_labels = (J < (int) q);
  arma::uvec oneuv = arma::ones<arma::uvec>(1);
  // shared elements: every sampled one, except alpha in the response model (then updated per outcome) unless
  // clu_share_alpha asks for alpha to be shared too
  clu_alpha_sep = (latent_model == 0) && alpha_sampling && (J < (int) q) && !clu_share_alpha;
  clu_elem = which_theta_elem;
  clu_bounds = c_theta_unif_bounds;
  if(clu_alpha_sep){
    const arma::uvec keep = arma::find(which_theta_elem != 3);
    clu_alpha_bounds = c_theta_unif_bounds.rows(arma::find(which_theta_elem == 3));
    clu_elem = which_theta_elem(keep);
    clu_bounds = c_theta_unif_bounds.rows(keep);
  }
  const int P = clu_elem.n_elem;
  
  if(J == (int) q){                          // not used by the drivers (J = q runs the original sampler)
    clu_z = arma::regspace<arma::uvec>(0, q - 1);
    clu_theta = theta;
  } else {
    // theta elements that are not sampled are shared within clusters, so they must agree across outcomes
    for(int e = 0; e < 4; e++){
      if(arma::any(clu_elem == (arma::uword) e) || (clu_alpha_sep && e == 3)) continue;
      if(arma::any(arma::abs(theta.row(e) - theta(e, 0)) > 1e-12))
        Rcpp::stop("With n_clusters < q, the theta elements that are not sampled must be equal across outcomes.");
    }
    // features: shared sampled elements on the proposal scale (log phi if nothing is sampled)
    arma::mat F(std::max(P, 1), q);
    for(unsigned int j = 0; j < q; j++){
      if(P > 0) F.col(j) = par_huvtransf_fwd(theta(clu_elem, oneuv * j), clu_bounds);
      else F(0, j) = std::log(theta(0, j));
    }
    if(z_start.n_elem == q){
      if(arma::any(z_start >= (arma::uword) J)) Rcpp::stop("cluster_start labels must be in 1..n_clusters.");
      clu_z = z_start;
    } else {
      clu_z = clu_kmeans(F, J);
    }
    clu_theta = arma::repmat(theta.col(0), 1, J);
    for(int c = 0; c < J; c++){
      arma::uvec mem = arma::find(clu_z == (arma::uword) c);
      if(mem.n_elem == 0 || P == 0) continue;
      arma::vec m = arma::mean(F.cols(mem), 1);
      clu_theta(clu_elem, oneuv * c) = par_huvtransf_back(m, clu_bounds);
    }
  }
  clu_adapt.clear();
  if(P > 0){
    arma::mat sd0 = 0.05 * arma::eye(P, P);
    for(int c = 0; c < J; c++) clu_adapt.push_back(RAMAdapt(P, sd0, 0.24));
  }
  clu_counts = arma::zeros<arma::umat>(J, 2);
  
  if(clu_alpha_sep){                         // P > 0 here: alpha alone runs clu_alpha_only (see clu_setup)
    clu_sep_start(true);
    return;
  }
  
  // factors: copies of a member's DagGP, rebuilt only where theta_c differs from that member's theta
  clu_dg.resize(J);
  for(int c = 0; c < J; c++){
    arma::uvec mem = arma::find(clu_z == (arma::uword) c);
    const unsigned int j0 = mem.n_elem ? mem(0) : 0;
    clu_dg[c] = daggps[j0];
    if(arma::any(clu_theta.col(c) != theta.col(j0))) clu_dg[c].update_theta(clu_theta.col(c));
  }
  clu_dg_alt = clu_dg;
  clu_sync_theta();
  for(unsigned int j = 0; j < q; j++) daggps[j] = clu_dg[clu_z(j)];
  compute_V();
}

// Alpha-separate start: caches at theta_c (clusters with equal fixed theta_c share one), then the outcome factors at
// (theta_{z_j}, alpha_j). On a cache failure: strict stops, otherwise returns false with the outcome factors untouched.
bool SpIOX::clu_sep_start(bool strict){
  const int J = clu_J;
  clu_theta.row(3).fill(arma::datum::nan);          // alpha is not a cluster parameter here
  arma::uvec acid(J);
  std::vector<AlphaCache> ac;
  for(int c = 0; c < J; c++){
    int id = -1;
    if(clu_elem.n_elem == 0){
      for(int d = 0; d < c && id < 0; d++){
        if(same_spatial(clu_theta.col(d), clu_theta.col(c))) id = acid(d);
      }
    }
    if(id < 0){
      ac.emplace_back();
      const int st = alpha_cache_build(ac.back(), daggps[0], clu_theta.col(c), num_threads);
      if(st != 0){
        if(!strict) return false;
        if(st == 2) Rcpp::stop("n_clusters < q with alpha sampled needs distinct coordinates (some are duplicated).");
        Rcpp::stop("clu_init: building the cluster cache failed.");
      }
      id = (int) ac.size() - 1;
    }
    acid(c) = id;
  }
  clu_ac = std::move(ac);
  clu_acid = acid;
  clu_sync_theta();
  for(int c = 0; c < J; c++){
    std::vector<DagGP*> dgs;
    std::vector<double> al;
    for(unsigned int j = 0; j < q; j++) if(clu_z(j) == (arma::uword) c){ dgs.push_back(&daggps[j]); al.push_back(theta(3, j)); }
    if(!alpha_cache_set(clu_ac[clu_acid(c)], dgs, al, num_threads)){
      if(!strict) return false;                     // factors written so far equal update_theta's up to rounding
      Rcpp::stop("clu_init: starting factors could not be built.");
    }
  }
  clu_alpha_adapt.assign(q, RAMAdapt(1, 0.05 * arma::eye(1, 1), 0.24));
  clu_alpha_counts = arma::zeros<arma::umat>(q, 2);
  clu_dg.clear(); clu_dg_alt.clear();
  daggps_alt.clear();                               // proposals never need per-outcome copies here
  compute_V();
  return true;
}

// No clusters, alpha the only sampled element (response model, Sigma sampled): fixed groups of outcomes with equal
// spatial parameters, one cache each, labels fixed. Leaves the original sampler in place if a cache cannot be built
// (e.g. duplicated coordinates).
void SpIOX::clu_alpha_only(){
  arma::uvec z(q);
  arma::mat U(4, 0);
  for(unsigned int j = 0; j < q; j++){
    int g = -1;
    for(unsigned int c = 0; c < U.n_cols && g < 0; c++){
      if(same_spatial(U.col(c), theta.col(j))) g = c;
    }
    if(g < 0){ U.insert_cols(U.n_cols, theta.col(j)); g = U.n_cols - 1; }
    z(j) = g;
  }
  clu_J = U.n_cols; clu_z = z; clu_theta = U; clu_e0 = 1.0;
  clu_sample_labels = false;
  clu_alpha_sep = true;
  clu_elem.reset();
  clu_bounds.reset();
  clu_alpha_bounds = c_theta_unif_bounds;           // 1 x 2: alpha is the only sampled element
  clu_adapt.clear();
  clu_counts = arma::zeros<arma::umat>(clu_J, 2);
  if(!clu_sep_start(false)){
    clu_alpha_sep = false;
    return;
  }
  clu_on = true;
  clu_report = false;
}

void SpIOX::clu_prior_draw(int c){
  arma::vec th = clu_theta.col(c);
  for(arma::uword r = 0; r < clu_elem.n_elem; r++){
    const double lo = clu_bounds(r, 0), hi = clu_bounds(r, 1);
    th(clu_elem(r)) = lo + (hi - lo) * R::unif_rand();
  }
  if(clu_alpha_sep){
    if(alpha_cache_build(clu_ac_alt, daggps[0], th, num_threads) != 0) return;   // unusable draw: keep theta_c
    std::swap(clu_ac[clu_acid(c)], clu_ac_alt);       // theta_c sampled: each cluster has its own cache
  } else {
    try { clu_dg_alt[c].update_theta(th); } catch (...) { return; }   // unbuildable draw: keep the current theta_c
    std::swap(clu_dg[c], clu_dg_alt[c]);
  }
  clu_theta.col(c) = th;
}

// ---------------------------------------------------------------------------------------------------------------
// theta_c | z, D and z | theta, D, with Sigma ~ IW(q, I) integrated out (D = W or Y - XB; in the response model with
// sample_beta, B_M is integrated out of the theta_c step and then drawn). Returns the outcomes whose factor changed
// (their daggps copy and V column are refreshed here).
arma::uvec SpIOX::clu_step(int it, bool update_theta, bool sample_beta){
  if(clu_alpha_sep) return clu_step_sep(it, update_theta, sample_beta);
  const int J = clu_J, P = clu_elem.n_elem;
  const double a_n = 0.5 * ((double) n + (double) q);
  const bool use_X = (latent_model == 0) && sample_beta && (p > 0);
  const double a_x = 0.5 * ((double) q + (double) n - (double) p);   // Sigma_{M|-M} | ... ~ IW(q + n - p, I + S)
  const arma::mat& D = (latent_model > 0) ? W : YXB;
  arma::uvec oneuv = arma::ones<arma::uvec>(1);
  arma::uvec changed = arma::zeros<arma::uvec>(q);
  compute_V();
  arma::mat G = V.t() * V;
  G.diag() += 1.0;
  double ldG = logdet_spd(G);
  
  const int nth = num_threads;
  // G columns of the outcomes in mem after their V columns changed (G = I + V^T V is kept current)
  auto refresh_G_cols = [&](const arma::uvec& mem){
    const arma::mat C = par_crossprod(V, arma::mat(V.cols(mem)), nth);   // q x m
    for(arma::uword r = 0; r < mem.n_elem; r++){ G.col(mem(r)) = C.col(r); G.row(mem(r)) = C.col(r).t(); }
    for(arma::uword r = 0; r < mem.n_elem; r++) G(mem(r), mem(r)) += 1.0;
  };

  // block regression of H_c Y_M on Z = [H_c X, V_-M] (response model, B_M integrated out); see the header.
  // Z^T Z + diag(0_p, I) = [Xt^T Xt, Xt^T V_-M; V_-M^T Xt, G_{-M,-M}] (Xt = H_c X), so only V^T [Xt, Yt] takes a pass
  // over V (threaded) and no n x k design is formed.
  struct RegBlock { arma::mat Mn, Lc, Bn; double lp; bool ok; };
  auto reg_block = [&](const DagGP& dg, const arma::uvec& mem, const arma::uvec& oth) -> RegBlock {
    RegBlock r; r.ok = false; r.lp = -arma::datum::inf;
    const arma::mat Yt = dg.H_times_A(arma::mat(Y.cols(mem)));
    const arma::mat Xt = dg.H_times_A(X);
    const int k = (int) p + (int) oth.n_elem, nm = mem.n_elem;
    arma::mat Ln(k, k), ZtY(k, nm);
    Ln.submat(0, 0, p - 1, p - 1) = Xt.t() * Xt;
    ZtY.rows(0, p - 1) = Xt.t() * Yt;
    if(oth.n_elem > 0){
      const arma::mat VXY = par_crossprod(V, arma::join_rows(Xt, Yt), nth);   // q x (p + m)
      const arma::mat VX = VXY.submat(oth, arma::regspace<arma::uvec>(0, p - 1));
      Ln.submat(p, 0, k - 1, p - 1) = VX;
      Ln.submat(0, p, p - 1, k - 1) = VX.t();
      Ln.submat(p, p, k - 1, k - 1) = G(oth, oth);
      ZtY.rows(p, k - 1) = VXY.submat(oth, arma::regspace<arma::uvec>(p, p + nm - 1));
    }
    if(!arma::chol(r.Lc, arma::symmatu(Ln), "lower")) return r;
    const arma::mat Wm = arma::solve(arma::trimatl(r.Lc), ZtY);
    r.Mn = arma::solve(arma::trimatu(r.Lc.t()), Wm);
    r.Bn = Yt.t() * Yt - Wm.t() * Wm;
    r.Bn.diag() += 1.0;
    const double m = (double) mem.n_elem;
    r.lp = m * 0.5 * dg.precision_logdeterminant - m * arma::accu(arma::log(r.Lc.diag())) - a_x * logdet_spd(r.Bn);
    r.ok = std::isfinite(r.lp);
    return r;
  };
  
  // ---- theta_c | z, D (and B_M in the response model with sample_beta)
  if(update_theta && P > 0){
    for(int c = 0; c < J; c++){
      arma::uvec mem = arma::find(clu_z == (arma::uword) c);
      if(mem.n_elem == 0){ clu_prior_draw(c); continue; }
      RAMAdapt& ram = clu_adapt[c];
      ram.count_proposal();
      clu_counts(c, 0)++;
      const arma::vec zz = arma::randn(P);
      const arma::vec cur = clu_theta(clu_elem, oneuv * c);
      const arma::vec alt = par_huvtransf_back(par_huvtransf_fwd(cur, clu_bounds) + ram.paramsd * zz, clu_bounds);
      arma::vec th_alt = clu_theta.col(c);
      th_alt(clu_elem) = alt;
      bool ok = th_alt.is_finite();
      if(ok){ try { clu_dg_alt[c].update_theta(th_alt); } catch (...) { ok = false; } }
      
      if(use_X){
        // response model, B sampled: B_M integrated out of the theta_c step, then drawn from p(B_M | theta, z, B_-M, Y)
        arma::uvec oth = arma::regspace<arma::uvec>(0, q - 1);
        oth.shed_rows(mem);
        const RegBlock rs_cur = reg_block(clu_dg[c], mem, oth);
        if(!rs_cur.ok) Rcpp::stop("clu_step: block regression failed at the current theta.");
        RegBlock rs_alt; rs_alt.ok = false;
        double logaccept = -arma::datum::inf;
        if(ok){
          rs_alt = reg_block(clu_dg_alt[c], mem, oth);
          logaccept = rs_alt.lp - rs_cur.lp + calc_jacobian(alt, cur, clu_bounds);
          if(sigmasq_sampling) logaccept += invgamma_logdens(th_alt(1), 2, 1) - invgamma_logdens(clu_theta(1, c), 2, 1);
          ok = rs_alt.ok && std::isfinite(logaccept);
        }
        const bool acc = ok && do_I_accept(logaccept);
        if(acc){
          clu_theta.col(c) = th_alt;
          std::swap(clu_dg[c], clu_dg_alt[c]);
          changed(mem).ones();
          clu_counts(c, 1)++;
        }
        // Sigma_{M|-M} ~ IW(q + n - p, I + S), [B_M; C] ~ MN(Mn, Lambda_n^-1, Sigma_{M|-M}); keep B_M
        const RegBlock& rs = acc ? rs_alt : rs_cur;
        const arma::mat Qm = arma::symmatu(arma::wishrnd(arma::inv_sympd(rs.Bn), 2.0 * a_x));
        const arma::mat Rm = arma::chol(arma::inv_sympd(Qm));                 // upper, Rm^T Rm = Sigma_{M|-M}
        const arma::mat Gam = rs.Mn + arma::solve(arma::trimatu(rs.Lc.t()), arma::mat(arma::randn(rs.Lc.n_rows, mem.n_elem))) * Rm;
        B.cols(mem) = Gam.rows(0, p - 1);
        YXB.cols(mem) = Y.cols(mem) - X * B.cols(mem);
        V.cols(mem) = clu_dg[c].H_times_A(arma::mat(YXB.cols(mem)));
        refresh_G_cols(mem);
        ram.update_ratios();
        if(theta_adapt_active) ram.adapt(zz, ok ? std::exp(logaccept) : 0.0, (int) clu_counts(c, 0));
        continue;
      }
      
      double logaccept = -arma::datum::inf, ldG_alt = 0.0;
      arma::mat V_alt, G_alt;
      if(ok){
        V_alt = clu_dg_alt[c].H_times_A(arma::mat(D.cols(mem)));
        arma::mat C = par_crossprod(V, V_alt, nth);               // q x |c|; the members' rows use V_alt
        C.rows(mem) = V_alt.t() * V_alt;
        G_alt = G;
        for(arma::uword r = 0; r < mem.n_elem; r++){ G_alt.col(mem(r)) = C.col(r); G_alt.row(mem(r)) = C.col(r).t(); }
        for(arma::uword r = 0; r < mem.n_elem; r++) G_alt(mem(r), mem(r)) += 1.0;
        ldG_alt = logdet_spd(G_alt);
        const double m = (double) mem.n_elem;
        logaccept = m * 0.5 * clu_dg_alt[c].precision_logdeterminant - a_n * ldG_alt
        - (m * 0.5 * clu_dg[c].precision_logdeterminant - a_n * ldG)
          + calc_jacobian(alt, cur, clu_bounds);
          if(sigmasq_sampling) logaccept += invgamma_logdens(th_alt(1), 2, 1) - invgamma_logdens(clu_theta(1, c), 2, 1);
          if(!std::isfinite(logaccept)) ok = false;
      }
      if(ok && do_I_accept(logaccept)){
        clu_theta.col(c) = th_alt;
        std::swap(clu_dg[c], clu_dg_alt[c]);
        V.cols(mem) = V_alt;
        G = G_alt; ldG = ldG_alt;
        changed(mem).ones();
        clu_counts(c, 1)++;
      }
      ram.update_ratios();
      if(theta_adapt_active) ram.adapt(zz, ok ? std::exp(logaccept) : 0.0, (int) clu_counts(c, 0));
    }
  }
  
  // ---- z | theta, D: Gibbs over the existing factors
  if(clu_sample_labels){
    // G is current here (updated on theta_c accepts and after the B_M draws)
    std::vector<arma::mat> Vc(J, arma::mat(n, q));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(num_threads)
#endif
    for(int t = 0; t < J * (int) q; t++){
      const int c = t / (int) q, j = t % (int) q;
      if(clu_z(j) == (arma::uword) c) Vc[c].col(j) = V.col(j);   // members: their current column
      else Vc[c].col(j) = clu_dg[c].H_times_A(arma::vec(D.col(j)));
    }
    arma::mat ldc(J, q);
    for(int c = 0; c < J; c++) ldc.row(c).fill(clu_dg[c].precision_logdeterminant);
    const std::vector<unsigned int> mv = label_sweep(clu_z, V, G, Vc, ldc, a_n, clu_e0, nth);
    for(unsigned int j : mv){ changed(j) = 1; clu_label_moves++; }
  }
  
  clu_sync_theta();
  arma::uvec ch = arma::find(changed);
#ifdef _OPENMP
#pragma omp parallel for num_threads(num_threads)
#endif
  for(int r = 0; r < (int) ch.n_elem; r++) copy_factor_values(daggps[ch(r)], clu_dg[clu_z(ch(r))]);
  return changed;
}

// ---------------------------------------------------------------------------------------------------------------
// Alpha-separate mode (response model, alpha sampled): theta_c holds the shared elements (phi, nu), alpha_j stays per
// outcome, and H_j = H(theta_{z_j}, alpha_j) comes from cluster z_j's cache. Sigma ~ IW(q, I) integrated out, D = Y - XB.
//   theta_c | z, alpha, B: one cache build per proposal, then the members' factors at their own alpha_j (one pass).
//   alpha_j | theta, z, B_-j: upd_theta_collapsed's per-outcome target with alpha_j the only moving element, i.e. the
//     regression of H_j y_j on Z = [H_j X, V_-j] with (beta_j, c, sigma2) integrated out when B is sampled; beta_j is
//     then drawn from it. Every outcome's proposal (and its current factor) is applied in one pass per cluster cache,
//     as they depend on no other outcome; Z^T Z comes from G = I + V^T V.
//   z_j | theta, alpha, D: Gibbs as in clu_step, each candidate cluster's factor taken at the outcome's alpha_j.
// The changed daggps[j] are rebuilt from their cluster cache at the end. Returns the outcomes whose factor changed.
arma::uvec SpIOX::clu_step_sep(int it, bool update_theta, bool sample_beta){
  const int J = clu_J, P = clu_elem.n_elem, nth = num_threads;
  const double a_n = 0.5 * ((double) n + (double) q);
  const bool use_X = sample_beta && (p > 0);
  const int pX = use_X ? (int) p : 0, nA = 1 + pX;
  const DagGP& dg0 = daggps[0];                       // DAG, coordinates and blocks (shared by every outcome)
  arma::uvec oneuv = arma::ones<arma::uvec>(1);
  arma::uvec changed = arma::zeros<arma::uvec>(q);
  compute_V();
  arma::mat G = V.t() * V;
  G.diag() += 1.0;
  double ldG = logdet_spd(G);
  arma::vec ld(q);                                    // log det(H_j^T H_j) of the current factors
  for(unsigned int j = 0; j < q; j++) ld(j) = daggps[j].precision_logdeterminant;
  
  // ---- theta_c | z, alpha, B
  if(update_theta && P > 0){
    for(int c = 0; c < J; c++){
      arma::uvec mem = arma::find(clu_z == (arma::uword) c);
      if(mem.n_elem == 0){ clu_prior_draw(c); continue; }
      const int m = mem.n_elem;
      RAMAdapt& ram = clu_adapt[c];
      ram.count_proposal();
      clu_counts(c, 0)++;
      const arma::vec zz = arma::randn(P);
      const arma::vec cur = clu_theta(clu_elem, oneuv * c);
      const arma::vec alt = par_huvtransf_back(par_huvtransf_fwd(cur, clu_bounds) + ram.paramsd * zz, clu_bounds);
      arma::vec th_alt = clu_theta.col(c);
      th_alt(clu_elem) = alt;
      bool ok = alt.is_finite() && (alpha_cache_build(clu_ac_alt, dg0, th_alt, nth) == 0);   // th_alt(3) is NaN here
      double logaccept = -arma::datum::inf, ldG_alt = 0.0;
      arma::mat V_alt, G_alt;
      arma::vec ld_alt(m);
      if(ok){
        const arma::mat Dm = YXB.cols(mem);
        V_alt.set_size(n, m);
        std::vector<AlphaJob> jobs(m);
        for(int r = 0; r < m; r++) jobs[r] = AlphaJob{theta(3, mem(r)), Dm.colptr(r), 1, V_alt.colptr(r), 0.0};
        alpha_cache_apply(clu_ac_alt, dg0, jobs, nth);
        for(int r = 0; r < m; r++) ld_alt(r) = jobs[r].ld;
        arma::mat C = par_crossprod(V, V_alt, nth);   // q x m; the members' rows use V_alt
        C.rows(mem) = V_alt.t() * V_alt;
        G_alt = G;
        for(int r = 0; r < m; r++){ G_alt.col(mem(r)) = C.col(r); G_alt.row(mem(r)) = C.col(r).t(); }
        for(int r = 0; r < m; r++) G_alt(mem(r), mem(r)) += 1.0;
        ldG_alt = logdet_spd(G_alt);
        logaccept = 0.5 * arma::accu(ld_alt) - a_n * ldG_alt - (0.5 * arma::accu(ld(mem)) - a_n * ldG)
          + calc_jacobian(alt, cur, clu_bounds);
        if(sigmasq_sampling) logaccept += invgamma_logdens(th_alt(1), 2, 1) - invgamma_logdens(clu_theta(1, c), 2, 1);
        if(!std::isfinite(logaccept)) ok = false;
      }
      if(ok && do_I_accept(logaccept)){
        clu_theta.col(c) = th_alt;
        std::swap(clu_ac[clu_acid(c)], clu_ac_alt);
        V.cols(mem) = V_alt;
        ld(mem) = ld_alt;
        G = G_alt; ldG = ldG_alt;
        changed(mem).ones();
        clu_counts(c, 1)++;
      }
      ram.update_ratios();
      if(theta_adapt_active) ram.adapt(zz, ok ? std::exp(logaccept) : 0.0, (int) clu_counts(c, 0));
    }
  }
  
  // ---- alpha_j | theta, z, B_-j (beta_j integrated out and then drawn when B is sampled)
  if(update_theta){
    // A_j = [y_j, X] (B sampled) or y_j - X b_j; H_j A_j at the current alpha_j (slice 2j) and the proposal (2j + 1)
    arma::mat A(n, (arma::uword) nA * q);
    for(unsigned int j = 0; j < q; j++){
      A.col(j * nA) = use_X ? Y.col(j) : YXB.col(j);
      if(use_X) A.cols(j * nA + 1, j * nA + pX) = X;
    }
    arma::cube HA(n, nA, 2 * q);
    arma::mat zz(1, q);
    arma::vec a_alt(q), ld_cur(q), ld_alt(q);
    for(unsigned int j = 0; j < q; j++){
      clu_alpha_adapt[j].count_proposal();
      clu_alpha_counts(j, 0)++;
      zz.col(j) = arma::randn(1);
      a_alt(j) = arma::as_scalar(par_huvtransf_back(par_huvtransf_fwd(arma::vec(1).fill(theta(3, j)), clu_alpha_bounds) +
        clu_alpha_adapt[j].paramsd * zz.col(j), clu_alpha_bounds));
    }
    for(int c = 0; c < J; c++){
      std::vector<AlphaJob> jobs;
      std::vector<unsigned int> who;
      for(unsigned int j = 0; j < q; j++){
        if(clu_z(j) != (arma::uword) c) continue;
        jobs.push_back(AlphaJob{theta(3, j), A.colptr(j * nA), nA, HA.slice_memptr(2 * j), 0.0});
        jobs.push_back(AlphaJob{a_alt(j), A.colptr(j * nA), nA, HA.slice_memptr(2 * j + 1), 0.0});
        who.push_back(j);
      }
      if(jobs.empty()) continue;
      alpha_cache_apply(clu_ac[clu_acid(c)], dg0, jobs, nth);
      for(size_t t = 0; t < who.size(); t++){ ld_cur(who[t]) = jobs[2 * t].ld; ld_alt(who[t]) = jobs[2 * t + 1].ld; }
    }
    
    // regression of Yt = H_j t_j on Z = [H_j X, V_-j] (see upd_theta_collapsed), through the Schur complement of
    // G_{-j,-j} = I + V_-j^T V_-j with K = (G_{-j,-j})^-1 taken from G^-1 in O(q^2) (no (q + p)^3 Cholesky):
    //   S = Xt^T Xt - VX^T K VX,  r = Xt^T yt - VX^T K Vy,  yt^T P_Z yt = Vy^T K Vy + r^T S^-1 r,
    //   log target = 1/2 logdet(H_j^T H_j) - 1/2 log|S| - a_n log(1/2 + (yt^T yt - yt^T P_Z yt) / 2) + const,
    // const = -1/2 log|G_{-j,-j}|, equal at the current and proposed alpha_j; then beta_j | . ~ N(S^-1 r, sigma2 S^-1).
    // Vy = V^T yt and VX = V^T Xt (row j unused) for both alphas come from one threaded pass over V.
    struct Reg { arma::vec u; arma::mat Ls; double an, bn, lp; bool ok; };
    auto reg = [&](const arma::mat& H, const arma::mat& M, const arma::mat& K, double ldj) -> Reg {
      Reg r; r.ok = false; r.lp = -arma::datum::inf;
      r.an = 0.5 * ((double) q + (double) n - (double) pX);
      if(!std::isfinite(ldj)) return r;
      const arma::vec yt = H.col(0);
      const arma::vec Vy = M.col(0);
      const arma::vec KVy = K * Vy;
      double quad = arma::dot(Vy, KVy), half_ldS = 0.0;
      if(pX > 0){
        const arma::mat Xt = H.cols(1, pX);
        const arma::mat VX = M.cols(1, pX);
        const arma::mat S = Xt.t() * Xt - VX.t() * (K * VX);
        const arma::vec rr = Xt.t() * yt - VX.t() * KVy;
        if(!arma::chol(r.Ls, arma::symmatu(S), "lower")) return r;
        r.u = arma::solve(arma::trimatl(r.Ls), rr);
        quad += arma::dot(r.u, r.u);
        half_ldS = arma::accu(arma::log(r.Ls.diag()));
      }
      r.bn = 0.5 + 0.5 * (arma::dot(yt, yt) - quad);
      r.lp = 0.5 * ldj - half_ldS - r.an * std::log(r.bn);
      r.ok = std::isfinite(r.lp);
      return r;
    };
    
    arma::mat Gi = arma::inv_sympd(arma::symmatu(G));   // G^-1, kept current through the sweep (O(q^2) per change)
    for(unsigned int j = 0; j < q; j++){
      RAMAdapt& ram = clu_alpha_adapt[j];
      const arma::mat HH(HA.slice_memptr(2 * j), n, 2 * nA, false, true);   // slices 2j, 2j + 1 are contiguous
      const arma::mat M = par_crossprod(V, HH, nth);                         // q x 2 nA
      const arma::mat K = ginv_drop(Gi, j);
      const Reg rc = reg(HA.slice(2 * j), M.cols(0, nA - 1), K, ld_cur(j));
      if(!rc.ok) Rcpp::stop("clu_step_sep: regression failed at the current alpha.");
      const Reg ra = reg(HA.slice(2 * j + 1), M.cols(nA, 2 * nA - 1), K, ld_alt(j));
      arma::vec cur(1), alt(1);
      cur(0) = theta(3, j); alt(0) = a_alt(j);
      double logaccept = ra.ok ? ra.lp - rc.lp + calc_jacobian(alt, cur, clu_alpha_bounds) : -arma::datum::inf;
      const bool ok = ra.ok && std::isfinite(logaccept);
      const bool acc = ok && do_I_accept(logaccept);
      if(acc){
        theta(3, j) = a_alt(j);
        ld(j) = ld_alt(j);
        changed(j) = 1;
        clu_alpha_counts(j, 1)++;
      }
      const int sel = acc ? 1 : 0;
      const arma::mat& Hs = HA.slice(2 * j + sel);
      const arma::mat Ms = M.cols(sel * nA, sel * nA + nA - 1);
      arma::vec a;                                     // new column j of G (when V_j changes): V_k^T v_j, k != j
      if(use_X){
        // beta_j | alpha, theta, B_-j, Y with (c, sigma2) integrated out
        const Reg& rs = acc ? ra : rc;
        const double s2 = 1.0 / R::rgamma(rs.an, 1.0 / rs.bn);
        const arma::vec bj = arma::solve(arma::trimatu(rs.Ls.t()), rs.u + std::sqrt(s2) * arma::vec(arma::randn(pX)));
        B.col(j) = bj;
        YXB.col(j) = Y.col(j) - X * bj;
        V.col(j) = Hs.col(0) - Hs.cols(1, pX) * bj;     // H_j (y_j - X b_j)
        a = Ms.col(0) - Ms.cols(1, pX) * bj;
      } else if(acc){
        V.col(j) = Hs.col(0);
        a = Ms.col(0);
      }
      if(a.n_elem){
        a(j) = 1.0 + arma::dot(V.col(j), V.col(j));
        G.col(j) = a;
        G.row(j) = a.t();
        ginv_replace(Gi, K, j, a);
      }
      ram.update_ratios();
      if(theta_adapt_active) ram.adapt(arma::vec(zz.col(j)), ok ? std::exp(logaccept) : 0.0, (int) clu_alpha_counts(j, 0));
    }
  }
  
  // ---- z | theta, alpha, D: Gibbs over the existing clusters
  if(clu_sample_labels){
    std::vector<arma::mat> Vc(J, arma::mat(n, q));
    arma::mat ldc(J, q);
    for(int c = 0; c < J; c++){
      std::vector<AlphaJob> jobs;
      std::vector<unsigned int> who;
      for(unsigned int j = 0; j < q; j++){
        if(clu_z(j) == (arma::uword) c){ Vc[c].col(j) = V.col(j); ldc(c, j) = ld(j); continue; }
        jobs.push_back(AlphaJob{theta(3, j), YXB.colptr(j), 1, Vc[c].colptr(j), 0.0});
        who.push_back(j);
      }
      alpha_cache_apply(clu_ac[clu_acid(c)], dg0, jobs, nth);
      for(size_t t = 0; t < who.size(); t++) ldc(c, who[t]) = jobs[t].ld;
    }
    const std::vector<unsigned int> mv = label_sweep(clu_z, V, G, Vc, ldc, a_n, clu_e0, nth);
    for(unsigned int j : mv){ ld(j) = ldc(clu_z(j), j); changed(j) = 1; clu_label_moves++; }
  }
  
  clu_sync_theta();
  // rebuild the changed factors from their cluster caches
  for(int c = 0; c < J; c++){
    std::vector<DagGP*> dgs;
    std::vector<double> al;
    for(unsigned int j = 0; j < q; j++){
      if(changed(j) && clu_z(j) == (arma::uword) c){ dgs.push_back(&daggps[j]); al.push_back(theta(3, j)); }
    }
    if(!dgs.empty() && !alpha_cache_set(clu_ac[clu_acid(c)], dgs, al, nth)) Rcpp::stop("clu_step_sep: rebuilding a factor failed.");
  }
  return changed;
}
