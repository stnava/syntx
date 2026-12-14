#include "../syntx_ops.h"

#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace syntx_aot {

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kSqrt2 = 1.41421356237309504880168872420969808;

inline int64_t mirror_idx_1d(int64_t k, int64_t n) {
  if (n <= 1) {
    return 0;
  }
  const int64_t period = 2 * (n - 1);
  int64_t m = std::abs(k) % period;
  return (m < n) ? m : (period - m);
}

// Exact Unser (1993) O(N) causal/anti-causal IIR cubic B-spline decomposition
// under whole-sample mirror boundary conditions (matches ITK BSplineDecompositionImageFilter to ~1e-15).
inline void unser_cubic_bspline_iir_1d(double* __restrict__ line, int64_t n) {
  if (n <= 1) {
    return;
  }
  const double z1 = std::sqrt(3.0) - 2.0;  // -0.2679491924311227
  for (int64_t k = 0; k < n; ++k) {
    line[k] *= 6.0;
  }

  const int64_t m = n - 1;
  double cp0 = 0.0;
  if (m <= 32) {
    // Exact finite geometric sum over one full mirror period 2 * m
    const int64_t per = 2 * m;
    double z_pow = 1.0;
    for (int64_t k = 0; k < per; ++k) {
      const int64_t idx = (k < n) ? k : (per - k);
      cp0 += z_pow * line[idx];
      z_pow *= z1;
    }
    cp0 /= (1.0 - z_pow);
  } else {
    // |z1|^36 < 2.5e-21 < float64 machine epsilon
    const int64_t kmax = std::min<int64_t>(m, 36);
    cp0 = line[0];
    double z_pow = z1;
    for (int64_t k = 1; k <= kmax; ++k) {
      cp0 += z_pow * line[k];
      z_pow *= z1;
    }
  }

  line[0] = cp0;
  for (int64_t k = 1; k < n; ++k) {
    line[k] = line[k] + z1 * line[k - 1];
  }

  line[n - 1] = (z1 / (z1 * z1 - 1.0)) * (line[n - 1] + z1 * line[n - 2]);
  for (int64_t k = n - 2; k >= 0; --k) {
    line[k] = z1 * (line[k + 1] - line[k]);
  }
}

template <typename scalar_t>
torch::Tensor bspline_prefilter_3d_iir_typed(const torch::Tensor& t_in, bool mirror_pad_2) {
  TORCH_CHECK(t_in.dim() == 5, "bspline_prefilter_3d_iir_cpu expects 5D (B, C, Z, Y, X)");
  auto c = t_in.contiguous().clone();
  const int64_t BC = c.size(0) * c.size(1);
  const int64_t Z = c.size(2);
  const int64_t Y = c.size(3);
  const int64_t X = c.size(4);
  if (c.numel() == 0) {
    return c;
  }

  scalar_t* __restrict__ ptr = c.data_ptr<scalar_t>();
  const int64_t YX = Y * X;
  const int64_t ZYX = Z * YX;

  // Pass 1: along X (stride 1)
  if (X > 1) {
    at::parallel_for(0, BC * Z * Y, 32, [&](int64_t begin, int64_t end) {
      std::vector<double> buf(static_cast<size_t>(X));
      for (int64_t row = begin; row < end; ++row) {
        scalar_t* __restrict__ p = ptr + row * X;
        for (int64_t x = 0; x < X; ++x) buf[x] = static_cast<double>(p[x]);
        unser_cubic_bspline_iir_1d(buf.data(), X);
        for (int64_t x = 0; x < X; ++x) p[x] = static_cast<scalar_t>(buf[x]);
      }
    });
  }

  // Pass 2: along Y (stride X), tiled 32 columns in L1
  if (Y > 1) {
    constexpr int64_t kTile = 32;
    const int64_t num_xt = (X + kTile - 1) / kTile;
    at::parallel_for(0, BC * Z * num_xt, 4, [&](int64_t begin, int64_t end) {
      std::vector<double> tile(static_cast<size_t>(kTile * Y));
      for (int64_t task = begin; task < end; ++task) {
        const int64_t bcz = task / num_xt;
        const int64_t xt = task - bcz * num_xt;
        const int64_t x0 = xt * kTile;
        const int64_t xw = std::min<int64_t>(kTile, X - x0);
        scalar_t* __restrict__ sl = ptr + bcz * YX + x0;

        for (int64_t y = 0; y < Y; ++y) {
          const scalar_t* __restrict__ src = sl + y * X;
          for (int64_t dx = 0; dx < xw; ++dx) {
            tile[dx * Y + y] = static_cast<double>(src[dx]);
          }
        }
        for (int64_t dx = 0; dx < xw; ++dx) {
          unser_cubic_bspline_iir_1d(tile.data() + dx * Y, Y);
        }
        for (int64_t y = 0; y < Y; ++y) {
          scalar_t* __restrict__ dst = sl + y * X;
          for (int64_t dx = 0; dx < xw; ++dx) {
            dst[dx] = static_cast<scalar_t>(tile[dx * Y + y]);
          }
        }
      }
    });
  }

  // Pass 3: along Z (stride YX), tiled 32 columns in L1
  if (Z > 1) {
    constexpr int64_t kTile = 32;
    const int64_t num_yxt = (YX + kTile - 1) / kTile;
    at::parallel_for(0, BC * num_yxt, 4, [&](int64_t begin, int64_t end) {
      std::vector<double> tile(static_cast<size_t>(kTile * Z));
      for (int64_t task = begin; task < end; ++task) {
        const int64_t bc = task / num_yxt;
        const int64_t yt = task - bc * num_yxt;
        const int64_t c0 = yt * kTile;
        const int64_t cw = std::min<int64_t>(kTile, YX - c0);
        scalar_t* __restrict__ vol = ptr + bc * ZYX + c0;

        for (int64_t z = 0; z < Z; ++z) {
          const scalar_t* __restrict__ src = vol + z * YX;
          for (int64_t dc = 0; dc < cw; ++dc) {
            tile[dc * Z + z] = static_cast<double>(src[dc]);
          }
        }
        for (int64_t dc = 0; dc < cw; ++dc) {
          unser_cubic_bspline_iir_1d(tile.data() + dc * Z, Z);
        }
        for (int64_t z = 0; z < Z; ++z) {
          scalar_t* __restrict__ dst = vol + z * YX;
          for (int64_t dc = 0; dc < cw; ++dc) {
            dst[dc] = static_cast<scalar_t>(tile[dc * Z + z]);
          }
        }
      }
    });
  }

  if (!mirror_pad_2) {
    return c;
  }

  // Fused 2-voxel whole-sample mirror padding -> (B, C, Z+4, Y+4, X+4)
  const int64_t Zp = Z + 4, Yp = Y + 4, Xp = X + 4;
  auto out = torch::empty({c.size(0), c.size(1), Zp, Yp, Xp}, c.options());
  scalar_t* __restrict__ dst = out.data_ptr<scalar_t>();

  std::vector<int64_t> mz(static_cast<size_t>(Zp)), my(static_cast<size_t>(Yp)), mx(static_cast<size_t>(Xp));
  for (int64_t i = 0; i < Zp; ++i) mz[i] = mirror_idx_1d(i - 2, Z);
  for (int64_t i = 0; i < Yp; ++i) my[i] = mirror_idx_1d(i - 2, Y);
  for (int64_t i = 0; i < Xp; ++i) mx[i] = mirror_idx_1d(i - 2, X);

  const int64_t YXp = Yp * Xp;
  const int64_t ZYXp = Zp * YXp;
  at::parallel_for(0, BC * Zp, 4, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t bc = task / Zp;
      const int64_t zp = task - bc * Zp;
      const int64_t z_src = mz[zp];
      const scalar_t* __restrict__ src_z = ptr + bc * ZYX + z_src * YX;
      scalar_t* __restrict__ dst_z = dst + bc * ZYXp + zp * YXp;
      for (int64_t yp = 0; yp < Yp; ++yp) {
        const scalar_t* __restrict__ src_y = src_z + my[yp] * X;
        scalar_t* __restrict__ dst_y = dst_z + yp * Xp;
        dst_y[0] = src_y[mx[0]];
        dst_y[1] = src_y[mx[1]];
        std::copy(src_y, src_y + X, dst_y + 2);
        dst_y[X + 2] = src_y[mx[X + 2]];
        dst_y[X + 3] = src_y[mx[X + 3]];
      }
    }
  });
  return out;
}

struct SincTrigTables {
  double cos_full[9][16];
  double sin_full[9][16];
  double cos_half[9][16];
  double sin_half[9][16];

  SincTrigTables() {
    for (int r = 1; r <= 8; ++r) {
      const double pi_over_r = kPi / static_cast<double>(r);
      for (int i = 0; i < 2 * r; ++i) {
        const int m = 1 - r + i;
        const double th = static_cast<double>(m) * pi_over_r;
        cos_full[r][i] = std::cos(th);
        sin_full[r][i] = std::sin(th);
        cos_half[r][i] = std::cos(0.5 * th);
        sin_half[r][i] = std::sin(0.5 * th);
      }
    }
  }
};

inline const SincTrigTables& sinc_trig_tables() {
  static const SincTrigTables tbl;
  return tbl;
}

inline void eval_sinc_window_weights(
    double dist,
    int R,
    int window_kind,
    double* __restrict__ w_out) {
  const int win_sz = 2 * R;
  if (dist == 0.0) {
    for (int i = 0; i < win_sz; ++i) {
      w_out[i] = (i == R - 1) ? 1.0 : 0.0;
    }
    return;
  }
  const auto& tbl = sinc_trig_tables();
  const double inv_r = 1.0 / static_cast<double>(R);
  const double pi_over_r = kPi * inv_r;
  // sin(pi * (dist - m)) = (-1)^m * sin(pi * dist): 1 sin call for all 2*R taps
  const double sin_pi_d = std::sin(kPi * dist);
  const double sign0 = ((1 - R) & 1) ? -1.0 : 1.0;

  if (window_kind == 2) {  // welch: zero extra trig calls
    const double inv_r2 = inv_r * inv_r;
    double x = dist + static_cast<double>(R);
    double sgn = sign0;
    for (int i = 0; i < win_sz; ++i) {
      x -= 1.0;
      const double sinc = (x == 0.0) ? 1.0 : ((sgn * sin_pi_d) / (kPi * x));
      w_out[i] = (1.0 - (x * x) * inv_r2) * sinc;
      sgn = -sgn;
    }
    return;
  }

  if (window_kind == 1) {  // cosine: 1 sin/cos pair at 0.5 * dist * pi / R
    const double a_half = dist * (0.5 * pi_over_r);
    const double ca = std::cos(a_half);
    const double sa = std::sin(a_half);
    const double* __restrict__ cm = tbl.cos_half[R];
    const double* __restrict__ sm = tbl.sin_half[R];
    double x = dist + static_cast<double>(R);
    double sgn = sign0;
    for (int i = 0; i < win_sz; ++i) {
      x -= 1.0;
      const double sinc = (x == 0.0) ? 1.0 : ((sgn * sin_pi_d) / (kPi * x));
      const double win = ca * cm[i] + sa * sm[i];
      w_out[i] = win * sinc;
      sgn = -sgn;
    }
    return;
  }

  // hamming (0), lanczos (3), blackman (4): 1 sin/cos pair at dist * pi / R
  const double alpha = dist * pi_over_r;
  const double ca = std::cos(alpha);
  const double sa = std::sin(alpha);
  const double* __restrict__ cm = tbl.cos_full[R];
  const double* __restrict__ sm = tbl.sin_full[R];
  double x = dist + static_cast<double>(R);
  double sgn = sign0;

  if (window_kind == 3) {  // lanczos
    for (int i = 0; i < win_sz; ++i) {
      x -= 1.0;
      if (x == 0.0) {
        w_out[i] = 1.0;
      } else {
        const double pix = kPi * x;
        const double z = x * pi_over_r;
        const double sin_z = sa * cm[i] - ca * sm[i];
        w_out[i] = ((sgn * sin_pi_d) * sin_z) / (pix * z);
      }
      sgn = -sgn;
    }
  } else if (window_kind == 4) {  // blackman
    for (int i = 0; i < win_sz; ++i) {
      x -= 1.0;
      const double sinc = (x == 0.0) ? 1.0 : ((sgn * sin_pi_d) / (kPi * x));
      const double c1 = ca * cm[i] + sa * sm[i];
      const double c2 = 2.0 * c1 * c1 - 1.0;
      w_out[i] = (0.42 + 0.5 * c1 + 0.08 * c2) * sinc;
      sgn = -sgn;
    }
  } else {  // hamming (0 or default)
    for (int i = 0; i < win_sz; ++i) {
      x -= 1.0;
      const double sinc = (x == 0.0) ? 1.0 : ((sgn * sin_pi_d) / (kPi * x));
      const double c1 = ca * cm[i] + sa * sm[i];
      w_out[i] = (0.54 + 0.46 * c1) * sinc;
      sgn = -sgn;
    }
  }
}

// 6-sweep unrolled Cyclic Symmetric Jacobi eigensolver on 3x3 double matrix A.
// Guaranteed orthonormal V (V^T V = I to ~1e-16) even on spherical/degenerate eigenvalues!
inline void sym3x3_jacobi_eigen(const double A_in[3][3], double w_asc[3], double V[3][3]) {
  double a00 = A_in[0][0], a01 = A_in[0][1], a02 = A_in[0][2];
  double a11 = A_in[1][1], a12 = A_in[1][2], a22 = A_in[2][2];

  V[0][0] = 1.0; V[0][1] = 0.0; V[0][2] = 0.0;
  V[1][0] = 0.0; V[1][1] = 1.0; V[1][2] = 0.0;
  V[2][0] = 0.0; V[2][1] = 0.0; V[2][2] = 1.0;

  auto rot = [&](double& app, double& aqq, double& apq, double& arp, double& arq, int p, int q) {
    if (std::abs(apq) <= 1e-15 * (std::abs(app) + std::abs(aqq))) {
      apq = 0.0;
      return;
    }
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = (tau >= 0.0)
        ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;

    app -= t * apq;
    aqq += t * apq;
    apq = 0.0;

    const double rp = arp, rq = arq;
    arp = c * rp - s * rq;
    arq = s * rp + c * rq;

    for (int i = 0; i < 3; ++i) {
      const double vip = V[i][p], viq = V[i][q];
      V[i][p] = c * vip - s * viq;
      V[i][q] = s * vip + c * viq;
    }
  };

  for (int sweep = 0; sweep < 6; ++sweep) {
    if (std::abs(a01) + std::abs(a02) + std::abs(a12) <= 1e-15 * (std::abs(a00) + std::abs(a11) + std::abs(a22))) {
      break;
    }
    rot(a00, a11, a01, a02, a12, 0, 1);
    rot(a00, a22, a02, a01, a12, 0, 2);
    rot(a11, a22, a12, a01, a02, 1, 2);
  }

  double d[3] = {a00, a11, a22};
  int ord[3] = {0, 1, 2};
  if (d[ord[0]] > d[ord[1]]) std::swap(ord[0], ord[1]);
  if (d[ord[1]] > d[ord[2]]) std::swap(ord[1], ord[2]);
  if (d[ord[0]] > d[ord[1]]) std::swap(ord[0], ord[1]);

  double V_sorted[3][3];
  for (int k = 0; k < 3; ++k) {
    w_asc[k] = d[ord[k]];
    for (int i = 0; i < 3; ++i) {
      V_sorted[i][k] = V[i][ord[k]];
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < 3; ++k) {
      V[i][k] = V_sorted[i][k];
    }
  }
}

inline double det3x3(const double M[9]) {
  return M[0] * (M[4] * M[8] - M[5] * M[7]) -
         M[1] * (M[3] * M[8] - M[5] * M[6]) +
         M[2] * (M[3] * M[7] - M[4] * M[6]);
}

// Exact SO(3) polar rotation R = U V^T (det(R) = +1, matching np.linalg.svd + reflection fix):
// Fast path: Higham scaled analytical-cofactor Newton iteration when det(F) > 1e-3 * ||F||_F^3.
// General path: 6-sweep Jacobi SVD on F^T F for reflected (det < 0) or near-singular matrices.
inline void polar_so3_3x3_double(const double F_in[9], double R_out[9]) {
  double f_norm2 = 0.0;
  for (int i = 0; i < 9; ++i) f_norm2 += F_in[i] * F_in[i];
  if (f_norm2 <= 1e-30) {
    R_out[0] = 1; R_out[1] = 0; R_out[2] = 0;
    R_out[3] = 0; R_out[4] = 1; R_out[5] = 0;
    R_out[6] = 0; R_out[7] = 0; R_out[8] = 1;
    return;
  }

  const double detF = det3x3(F_in);
  const double f_norm3 = f_norm2 * std::sqrt(f_norm2);

  if (detF > 1e-3 * f_norm3) {
    double X[9];
    std::copy(F_in, F_in + 9, X);
    for (int it = 0; it < 8; ++it) {
      // Cofactor matrix C = det(X) * X^{-T}
      double C[9];
      C[0] = X[4] * X[8] - X[5] * X[7];
      C[1] = X[5] * X[6] - X[3] * X[8];
      C[2] = X[3] * X[7] - X[4] * X[6];
      C[3] = X[2] * X[7] - X[1] * X[8];
      C[4] = X[0] * X[8] - X[2] * X[6];
      C[5] = X[1] * X[6] - X[0] * X[7];
      C[6] = X[1] * X[5] - X[2] * X[4];
      C[7] = X[2] * X[3] - X[0] * X[5];
      C[8] = X[0] * X[4] - X[1] * X[3];

      const double detX = X[0] * C[0] + X[1] * C[1] + X[2] * C[2];
      if (detX <= 1e-20) break;
      const double inv_det = 1.0 / detX;

      double xn2 = 0.0, in2 = 0.0;
      double X_invT[9];
      for (int i = 0; i < 9; ++i) {
        X_invT[i] = C[i] * inv_det;
        xn2 += X[i] * X[i];
        in2 += X_invT[i] * X_invT[i];
      }
      const double gamma = std::pow(in2 / xn2, 0.25);
      const double inv_gamma = 1.0 / gamma;
      double diff2 = 0.0;
      for (int i = 0; i < 9; ++i) {
        const double xn = 0.5 * (gamma * X[i] + inv_gamma * X_invT[i]);
        const double d = xn - X[i];
        diff2 += d * d;
        X[i] = xn;
      }
      if (diff2 <= 1e-28) {
        break;
      }
    }
    if (std::abs(det3x3(X) - 1.0) < 1e-7) {
      std::copy(X, X + 9, R_out);
      return;
    }
  }

  // General / reflection / singular path via exact 3x3 Jacobi eigendecomposition of F^T F
  double FTF[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      FTF[i][j] = F_in[0 * 3 + i] * F_in[0 * 3 + j] +
                  F_in[1 * 3 + i] * F_in[1 * 3 + j] +
                  F_in[2 * 3 + i] * F_in[2 * 3 + j];
    }
  }
  double w_asc[3], V_asc[3][3];
  sym3x3_jacobi_eigen(FTF, w_asc, V_asc);

  // Descending singular order: col 0 -> largest (w_asc[2]), col 1 -> middle (w_asc[1]), col 2 -> smallest (w_asc[0])
  double V[3][3];
  double sig[3] = {
      std::sqrt(std::max(0.0, w_asc[2])),
      std::sqrt(std::max(0.0, w_asc[1])),
      std::sqrt(std::max(0.0, w_asc[0]))};
  for (int i = 0; i < 3; ++i) {
    V[i][0] = V_asc[i][2];
    V[i][1] = V_asc[i][1];
    V[i][2] = V_asc[i][0];
  }
  // Ensure det(V) == +1 so U = F V diag(1/sig) determines handedness cleanly
  const double detV =
      V[0][0] * (V[1][1] * V[2][2] - V[1][2] * V[2][1]) -
      V[0][1] * (V[1][0] * V[2][2] - V[1][2] * V[2][0]) +
      V[0][2] * (V[1][0] * V[2][1] - V[1][1] * V[2][0]);
  if (detV < 0.0) {
    V[0][2] = -V[0][2];
    V[1][2] = -V[1][2];
    V[2][2] = -V[2][2];
  }

  // Compute B = F @ V
  double B[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < 3; ++k) {
      B[i][k] = F_in[i * 3 + 0] * V[0][k] + F_in[i * 3 + 1] * V[1][k] + F_in[i * 3 + 2] * V[2][k];
    }
  }

  const double eps = 1e-12 * std::sqrt(f_norm2);
  double u0[3], u1[3], u2[3];

  if (sig[0] > eps) {
    const double inv0 = 1.0 / sig[0];
    u0[0] = B[0][0] * inv0; u0[1] = B[1][0] * inv0; u0[2] = B[2][0] * inv0;
  } else {
    u0[0] = 1.0; u0[1] = 0.0; u0[2] = 0.0;
  }

  if (sig[1] > eps) {
    double t1[3] = {B[0][1], B[1][1], B[2][1]};
    const double d01 = t1[0] * u0[0] + t1[1] * u0[1] + t1[2] * u0[2];
    t1[0] -= d01 * u0[0]; t1[1] -= d01 * u0[1]; t1[2] -= d01 * u0[2];
    const double n1 = std::sqrt(t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]);
    if (n1 > 1e-14) {
      u1[0] = t1[0] / n1; u1[1] = t1[1] / n1; u1[2] = t1[2] / n1;
    } else {
      sig[1] = 0.0;
    }
  }
  if (sig[1] <= eps) {
    // Pick unit vector orthogonal to u0
    int min_ax = (std::abs(u0[1]) < std::abs(u0[0])) ? 1 : 0;
    if (std::abs(u0[2]) < std::abs(u0[min_ax])) min_ax = 2;
    double e[3] = {0.0, 0.0, 0.0};
    e[min_ax] = 1.0;
    const double dot_e = e[0] * u0[0] + e[1] * u0[1] + e[2] * u0[2];
    e[0] -= dot_e * u0[0]; e[1] -= dot_e * u0[1]; e[2] -= dot_e * u0[2];
    const double ne = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    u1[0] = e[0] / ne; u1[1] = e[1] / ne; u1[2] = e[2] / ne;
  }

  // Right-handed u2 = u0 x u1 Guarantees det([u0, u1, u2]) == +1, and since det(V) == +1,
  // R = U @ V^T automatically has det(R) == +1 (matching reflection negation of smallest singular vector!)
  u2[0] = u0[1] * u1[2] - u0[2] * u1[1];
  u2[1] = u0[2] * u1[0] - u0[0] * u1[2];
  u2[2] = u0[0] * u1[1] - u0[1] * u1[0];

  const double U[3][3] = {
      {u0[0], u1[0], u2[0]},
      {u0[1], u1[1], u2[1]},
      {u0[2], u1[2], u2[2]}};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      R_out[i * 3 + j] = U[i][0] * V[j][0] + U[i][1] * V[j][1] + U[i][2] * V[j][2];
    }
  }
}

}  // namespace

torch::Tensor bspline_prefilter_3d_iir_cpu(
    const torch::Tensor& t_bcdhw,
    bool mirror_pad_2) {
  torch::Tensor out;
  AT_DISPATCH_FLOATING_TYPES(t_bcdhw.scalar_type(), "bspline_prefilter_3d_iir_cpu", [&]() {
    out = bspline_prefilter_3d_iir_typed<scalar_t>(t_bcdhw, mirror_pad_2);
  });
  return out;
}

torch::Tensor bspline_sample_cidx_3d_cpu(
    const torch::Tensor& c_pad,
    const torch::Tensor& cidx_b,
    int64_t nx,
    int64_t ny,
    int64_t nz,
    bool check_inside,
    double defaultvalue,
    const c10::optional<torch::Tensor>& scales) {
  TORCH_CHECK(c_pad.dim() == 5 && cidx_b.dim() == 3 && cidx_b.size(2) == 3, "Invalid bspline_sample_cidx_3d shapes");
  auto cp_c = c_pad.contiguous();
  auto ci_c = cidx_b.to(cp_c.scalar_type()).contiguous();

  const int64_t B = cp_c.size(0);
  const int64_t C = cp_c.size(1);
  const int64_t Zp = cp_c.size(2);
  const int64_t Yp = cp_c.size(3);
  const int64_t Xp = cp_c.size(4);
  const int64_t n_pts = ci_c.size(1);
  const int64_t b_grid = ci_c.size(0);

  auto out = torch::empty({B, C, n_pts}, cp_c.options());
  if (n_pts == 0 || B * C == 0) {
    return out;
  }

  std::vector<double> sc_bc(static_cast<size_t>(B * C), 1.0);
  if (scales.has_value() && scales->defined()) {
    auto s_cpu = scales->to(torch::kFloat64).cpu().contiguous();
    const double* sp = s_cpu.data_ptr<double>();
    if (s_cpu.numel() == B) {
      for (int64_t b = 0; b < B; ++b) {
        for (int64_t ch = 0; ch < C; ++ch) sc_bc[b * C + ch] = sp[b];
      }
    } else {
      TORCH_CHECK(s_cpu.numel() == B * C, "scales numel must be B or B*C");
      std::copy(sp, sp + B * C, sc_bc.begin());
    }
  }

  AT_DISPATCH_FLOATING_TYPES(cp_c.scalar_type(), "bspline_sample_cidx_3d_cpu", [&]() {
    const scalar_t* __restrict__ cp_ptr = cp_c.data_ptr<scalar_t>();
    const scalar_t* __restrict__ ci_ptr = ci_c.data_ptr<scalar_t>();
    scalar_t* __restrict__ out_ptr = out.data_ptr<scalar_t>();

    const double xmax = static_cast<double>(nx) - 0.5 - 1e-6;
    const double ymax = static_cast<double>(ny) - 0.5 - 1e-6;
    const double zmax = static_cast<double>(nz) - 0.5 - 1e-6;
    const double x_hi_in = static_cast<double>(nx) - 0.5 - 1e-5;
    const double y_hi_in = static_cast<double>(ny) - 0.5 - 1e-5;
    const double z_hi_in = static_cast<double>(nz) - 0.5 - 1e-5;
    const int64_t YXp = Yp * Xp;
    const int64_t ZYXp = Zp * YXp;

    at::parallel_for(0, B * n_pts, 4096, [&](int64_t begin, int64_t end) {
      for (int64_t tid = begin; tid < end; ++tid) {
        const int64_t b = tid / n_pts;
        const int64_t p = tid - b * n_pts;
        const int64_t bg = (b_grid == 1) ? 0 : b;
        const scalar_t* pt = ci_ptr + (bg * n_pts + p) * 3;
        const double rx = static_cast<double>(pt[0]);
        const double ry = static_cast<double>(pt[1]);
        const double rz = static_cast<double>(pt[2]);

        if (check_inside) {
          const bool inside =
              (rx >= -0.5 - 1e-5 && rx < x_hi_in) &&
              (ry >= -0.5 - 1e-5 && ry < y_hi_in) &&
              (rz >= -0.5 - 1e-5 && rz < z_hi_in);
          if (!inside) {
            for (int64_t ch = 0; ch < C; ++ch) {
              out_ptr[(b * C + ch) * n_pts + p] = static_cast<scalar_t>(defaultvalue * sc_bc[b * C + ch]);
            }
            continue;
          }
        }

        const double cx = std::clamp(rx, -0.5, xmax);
        const double cy = std::clamp(ry, -0.5, ymax);
        const double cz = std::clamp(rz, -0.5, zmax);

        auto weights4 = [](double c, int64_t n_pad, int64_t idx[4], double w[4]) {
          const double fl = std::floor(c);
          const double t = c - fl;
          const double t2 = t * t;
          const double t3 = t2 * t;
          const double omt = 1.0 - t;
          w[0] = (1.0 / 6.0) * (omt * omt * omt);
          w[1] = (1.0 / 6.0) * (3.0 * t3 - 6.0 * t2 + 4.0);
          w[2] = (1.0 / 6.0) * (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0);
          w[3] = (1.0 / 6.0) * t3;
          const int64_t base = static_cast<int64_t>(fl) + 1;  // +2 mirror pad - 1
          for (int k = 0; k < 4; ++k) {
            idx[k] = std::clamp<int64_t>(base + k, 0, n_pad - 1);
          }
        };

        int64_t ix[4], iy[4], iz[4];
        double wx[4], wy[4], wz[4];
        weights4(cx, Xp, ix, wx);
        weights4(cy, Yp, iy, wy);
        weights4(cz, Zp, iz, wz);

        for (int64_t ch = 0; ch < C; ++ch) {
          const scalar_t* __restrict__ vol = cp_ptr + (b * C + ch) * ZYXp;
          double acc_z = 0.0;
          for (int kz = 0; kz < 4; ++kz) {
            const scalar_t* __restrict__ sl_z = vol + iz[kz] * YXp;
            double acc_y = 0.0;
            for (int ky = 0; ky < 4; ++ky) {
              const scalar_t* __restrict__ row_y = sl_z + iy[ky] * Xp;
              const double acc_x =
                  wx[0] * static_cast<double>(row_y[ix[0]]) +
                  wx[1] * static_cast<double>(row_y[ix[1]]) +
                  wx[2] * static_cast<double>(row_y[ix[2]]) +
                  wx[3] * static_cast<double>(row_y[ix[3]]);
              acc_y += wy[ky] * acc_x;
            }
            acc_z += wz[kz] * acc_y;
          }
          out_ptr[(b * C + ch) * n_pts + p] = static_cast<scalar_t>(acc_z * sc_bc[b * C + ch]);
        }
      }
    });
  });

  return out;
}

torch::Tensor windowed_sinc_sample_3d_cpu(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    int64_t window_kind,
    int64_t radius,
    bool check_inside,
    double defaultvalue) {
  TORCH_CHECK(vol_bcdhw.dim() == 5, "windowed_sinc_sample_3d_cpu expects 5D (B, C, Z, Y, X)");
  TORCH_CHECK(radius >= 1 && radius <= 8, "radius must be in [1, 8]");
  auto vol_c = vol_bcdhw.contiguous();
  auto ci_2d = (cidx.dim() == 3) ? cidx.contiguous() : cidx.contiguous().view({1, -1, 3});
  ci_2d = ci_2d.to(vol_c.scalar_type()).contiguous();

  const int64_t B = vol_c.size(0);
  const int64_t C = vol_c.size(1);
  const int64_t Z = vol_c.size(2);
  const int64_t Y = vol_c.size(3);
  const int64_t X = vol_c.size(4);
  const int64_t n_pts = ci_2d.size(1);
  const int64_t b_grid = ci_2d.size(0);
  const int R = static_cast<int>(radius);
  const int win_sz = 2 * R;

  auto out = torch::empty({B, C, n_pts}, vol_c.options());
  if (n_pts == 0 || B * C == 0) {
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES(vol_c.scalar_type(), "windowed_sinc_sample_3d_cpu", [&]() {
    const scalar_t* __restrict__ vp = vol_c.data_ptr<scalar_t>();
    const scalar_t* __restrict__ cp = ci_2d.data_ptr<scalar_t>();
    scalar_t* __restrict__ op = out.data_ptr<scalar_t>();

    const double x_hi_in = static_cast<double>(X) - 0.5 - 1e-5;
    const double y_hi_in = static_cast<double>(Y) - 0.5 - 1e-5;
    const double z_hi_in = static_cast<double>(Z) - 0.5 - 1e-5;
    const int64_t YX = Y * X;
    const int64_t ZYX = Z * YX;

    at::parallel_for(0, B * n_pts, 2048, [&](int64_t begin, int64_t end) {
      double wx[16], wy[16], wz[16];
      int64_t ix[16], iy[16], iz[16];
      int vx_cnt, vy_cnt, vz_cnt;
      double wx_v[16], wy_v[16], wz_v[16];

      for (int64_t tid = begin; tid < end; ++tid) {
        const int64_t b = tid / n_pts;
        const int64_t p = tid - b * n_pts;
        const int64_t bg = (b_grid == 1) ? 0 : b;
        const scalar_t* pt = cp + (bg * n_pts + p) * 3;
        const double cx = static_cast<double>(pt[0]);
        const double cy = static_cast<double>(pt[1]);
        const double cz = static_cast<double>(pt[2]);

        if (check_inside) {
          const bool inside =
              (cx >= -0.5 - 1e-5 && cx < x_hi_in) &&
              (cy >= -0.5 - 1e-5 && cy < y_hi_in) &&
              (cz >= -0.5 - 1e-5 && cz < z_hi_in);
          if (!inside) {
            for (int64_t ch = 0; ch < C; ++ch) {
              op[(b * C + ch) * n_pts + p] = static_cast<scalar_t>(defaultvalue);
            }
            continue;
          }
        }

        const double bx_f = std::floor(cx);
        const double by_f = std::floor(cy);
        const double bz_f = std::floor(cz);
        eval_sinc_window_weights(cx - bx_f, R, static_cast<int>(window_kind), wx);
        eval_sinc_window_weights(cy - by_f, R, static_cast<int>(window_kind), wy);
        eval_sinc_window_weights(cz - bz_f, R, static_cast<int>(window_kind), wz);

        const int64_t x_start = static_cast<int64_t>(bx_f) + 1 - R;
        const int64_t y_start = static_cast<int64_t>(by_f) + 1 - R;
        const int64_t z_start = static_cast<int64_t>(bz_f) + 1 - R;

        // Branch-free unrolled interior fast path for ANTs standard VRadius=3 (216 contiguous taps)
        if (R == 3 && x_start >= 0 && x_start + 6 <= X && y_start >= 0 && y_start + 6 <= Y &&
            z_start >= 0 && z_start + 6 <= Z) {
          const scalar_t wx0 = static_cast<scalar_t>(wx[0]), wx1 = static_cast<scalar_t>(wx[1]);
          const scalar_t wx2 = static_cast<scalar_t>(wx[2]), wx3 = static_cast<scalar_t>(wx[3]);
          const scalar_t wx4 = static_cast<scalar_t>(wx[4]), wx5 = static_cast<scalar_t>(wx[5]);
          const int64_t base_off = z_start * YX + y_start * X + x_start;

          for (int64_t ch = 0; ch < C; ++ch) {
            const scalar_t* __restrict__ vol_base = vp + (b * C + ch) * ZYX + base_off;
            scalar_t acc_z = static_cast<scalar_t>(0);
            for (int kz = 0; kz < 6; ++kz) {
              const scalar_t* __restrict__ sl_z = vol_base + kz * YX;
              scalar_t acc_y = static_cast<scalar_t>(0);
              for (int ky = 0; ky < 6; ++ky) {
                const scalar_t* __restrict__ r_ptr = sl_z + ky * X;
                const scalar_t acc_x =
                    r_ptr[0] * wx0 + r_ptr[1] * wx1 + r_ptr[2] * wx2 +
                    r_ptr[3] * wx3 + r_ptr[4] * wx4 + r_ptr[5] * wx5;
                acc_y += static_cast<scalar_t>(wy[ky]) * acc_x;
              }
              acc_z += static_cast<scalar_t>(wz[kz]) * acc_y;
            }
            op[(b * C + ch) * n_pts + p] = acc_z;
          }
          continue;
        }

        // Filter to in-bounds [0, N-1] taps (ITK ConstantBoundaryCondition = 0 outside!)
        vx_cnt = 0;
        for (int k = 0; k < win_sz; ++k) {
          const int64_t idx = x_start + k;
          if (idx >= 0 && idx < X && wx[k] != 0.0) {
            ix[vx_cnt] = idx;
            wx_v[vx_cnt] = wx[k];
            ++vx_cnt;
          }
        }
        vy_cnt = 0;
        for (int k = 0; k < win_sz; ++k) {
          const int64_t idx = y_start + k;
          if (idx >= 0 && idx < Y && wy[k] != 0.0) {
            iy[vy_cnt] = idx * X;
            wy_v[vy_cnt] = wy[k];
            ++vy_cnt;
          }
        }
        vz_cnt = 0;
        for (int k = 0; k < win_sz; ++k) {
          const int64_t idx = z_start + k;
          if (idx >= 0 && idx < Z && wz[k] != 0.0) {
            iz[vz_cnt] = idx * YX;
            wz_v[vz_cnt] = wz[k];
            ++vz_cnt;
          }
        }

        for (int64_t ch = 0; ch < C; ++ch) {
          const scalar_t* __restrict__ vol = vp + (b * C + ch) * ZYX;
          double acc_z = 0.0;
          for (int kz = 0; kz < vz_cnt; ++kz) {
            const scalar_t* __restrict__ sl_z = vol + iz[kz];
            double acc_y = 0.0;
            for (int ky = 0; ky < vy_cnt; ++ky) {
              const scalar_t* __restrict__ row_y = sl_z + iy[ky];
              double acc_x = 0.0;
              for (int kx = 0; kx < vx_cnt; ++kx) {
                acc_x += wx_v[kx] * static_cast<double>(row_y[ix[kx]]);
              }
              acc_y += wy_v[ky] * acc_x;
            }
            acc_z += wz_v[kz] * acc_y;
          }
          op[(b * C + ch) * n_pts + p] = static_cast<scalar_t>(acc_z);
        }
      }
    });
  });

  return out;
}

torch::Tensor gaussian_sample_3d_cpu(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    const torch::Tensor& sigma_vox_xyz,
    double alpha,
    bool check_inside,
    double defaultvalue) {
  TORCH_CHECK(vol_bcdhw.dim() == 5, "gaussian_sample_3d_cpu expects 5D (B, C, Z, Y, X)");
  auto vol_c = vol_bcdhw.contiguous();
  auto ci_2d = (cidx.dim() == 3) ? cidx.contiguous() : cidx.contiguous().view({1, -1, 3});
  ci_2d = ci_2d.to(vol_c.scalar_type()).contiguous();
  auto sv_c = sigma_vox_xyz.to(torch::kFloat64).cpu().contiguous();
  TORCH_CHECK(sv_c.numel() == 3, "sigma_vox_xyz must have 3 elements");

  const double sig_x = std::max(sv_c.data_ptr<double>()[0], 1e-6);
  const double sig_y = std::max(sv_c.data_ptr<double>()[1], 1e-6);
  const double sig_z = std::max(sv_c.data_ptr<double>()[2], 1e-6);
  const double sf_x = 1.0 / (kSqrt2 * sig_x);
  const double sf_y = 1.0 / (kSqrt2 * sig_y);
  const double sf_z = 1.0 / (kSqrt2 * sig_z);
  const double cut_x = sig_x * alpha;
  const double cut_y = sig_y * alpha;
  const double cut_z = sig_z * alpha;

  const int64_t B = vol_c.size(0);
  const int64_t C = vol_c.size(1);
  const int64_t Z = vol_c.size(2);
  const int64_t Y = vol_c.size(3);
  const int64_t X = vol_c.size(4);
  const int64_t n_pts = ci_2d.size(1);
  const int64_t b_grid = ci_2d.size(0);

  auto out = torch::empty({B, C, n_pts}, vol_c.options());
  if (n_pts == 0 || B * C == 0) {
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES(vol_c.scalar_type(), "gaussian_sample_3d_cpu", [&]() {
    const scalar_t* __restrict__ vp = vol_c.data_ptr<scalar_t>();
    const scalar_t* __restrict__ cp = ci_2d.data_ptr<scalar_t>();
    scalar_t* __restrict__ op = out.data_ptr<scalar_t>();

    const double x_hi_in = static_cast<double>(X) - 0.5 - 1e-5;
    const double y_hi_in = static_cast<double>(Y) - 0.5 - 1e-5;
    const double z_hi_in = static_cast<double>(Z) - 0.5 - 1e-5;
    const int64_t YX = Y * X;
    const int64_t ZYX = Z * YX;

    at::parallel_for(0, B * n_pts, 2048, [&](int64_t begin, int64_t end) {
      std::vector<double> wx, wy, wz;
      for (int64_t tid = begin; tid < end; ++tid) {
        const int64_t b = tid / n_pts;
        const int64_t p = tid - b * n_pts;
        const int64_t bg = (b_grid == 1) ? 0 : b;
        const scalar_t* pt = cp + (bg * n_pts + p) * 3;
        const double cx = static_cast<double>(pt[0]);
        const double cy = static_cast<double>(pt[1]);
        const double cz = static_cast<double>(pt[2]);

        if (check_inside) {
          const bool inside =
              (cx >= -0.5 - 1e-5 && cx < x_hi_in) &&
              (cy >= -0.5 - 1e-5 && cy < y_hi_in) &&
              (cz >= -0.5 - 1e-5 && cz < z_hi_in);
          if (!inside) {
            for (int64_t ch = 0; ch < C; ++ch) {
              op[(b * C + ch) * n_pts + p] = static_cast<scalar_t>(defaultvalue);
            }
            continue;
          }
        }

        auto build_erf_1d = [](double c, int64_t N, double cut, double sf, int64_t& beg_out, std::vector<double>& w_vec) -> bool {
          const int64_t beg = std::max<int64_t>(0, static_cast<int64_t>(std::floor(c + 0.5 - cut)));
          const int64_t hi = std::min<int64_t>(N, std::max<int64_t>(beg + 1, static_cast<int64_t>(std::ceil(c + 0.5 + cut))));
          const int64_t len = hi - beg;
          if (len <= 0) return false;
          beg_out = beg;
          w_vec.resize(static_cast<size_t>(len));
          double t = (-0.5 - c + static_cast<double>(beg)) * sf;
          double e_last = std::erf(t);
          double w_sum = 0.0;
          for (int64_t i = 0; i < len; ++i) {
            t += sf;
            const double e_now = std::erf(t);
            const double wi = e_now - e_last;
            w_vec[i] = wi;
            w_sum += wi;
            e_last = e_now;
          }
          if (w_sum <= 1e-30) {
            const double u = 1.0 / static_cast<double>(len);
            for (int64_t i = 0; i < len; ++i) w_vec[i] = u;
          } else {
            const double inv_s = 1.0 / w_sum;
            for (int64_t i = 0; i < len; ++i) w_vec[i] *= inv_s;
          }
          return true;
        };

        int64_t bx0 = 0, by0 = 0, bz0 = 0;
        if (!build_erf_1d(cx, X, cut_x, sf_x, bx0, wx) ||
            !build_erf_1d(cy, Y, cut_y, sf_y, by0, wy) ||
            !build_erf_1d(cz, Z, cut_z, sf_z, bz0, wz)) {
          for (int64_t ch = 0; ch < C; ++ch) {
            op[(b * C + ch) * n_pts + p] = static_cast<scalar_t>(defaultvalue);
          }
          continue;
        }

        const int64_t lx = static_cast<int64_t>(wx.size());
        const int64_t ly = static_cast<int64_t>(wy.size());
        const int64_t lz = static_cast<int64_t>(wz.size());

        for (int64_t ch = 0; ch < C; ++ch) {
          const scalar_t* __restrict__ vol = vp + (b * C + ch) * ZYX;
          double acc_z = 0.0;
          for (int64_t kz = 0; kz < lz; ++kz) {
            const scalar_t* __restrict__ sl_z = vol + (bz0 + kz) * YX;
            double acc_y = 0.0;
            for (int64_t ky = 0; ky < ly; ++ky) {
              const scalar_t* __restrict__ row_y = sl_z + (by0 + ky) * X + bx0;
              double acc_x = 0.0;
              for (int64_t kx = 0; kx < lx; ++kx) {
                acc_x += wx[kx] * static_cast<double>(row_y[kx]);
              }
              acc_y += wy[ky] * acc_x;
            }
            acc_z += wz[kz] * acc_y;
          }
          op[(b * C + ch) * n_pts + p] = static_cast<scalar_t>(acc_z);
        }
      }
    });
  });

  return out;
}

torch::Tensor polar_decomp_3x3_cpu(const torch::Tensor& F) {
  TORCH_CHECK(F.dim() >= 2 && F.size(-1) == 3 && F.size(-2) == 3, "polar_decomp_3x3_cpu expects (..., 3, 3)");
  auto f_c = F.contiguous();
  auto out = torch::empty_like(f_c);
  const int64_t n = f_c.numel() / 9;
  if (n == 0) {
    return out;
  }

  AT_DISPATCH_FLOATING_TYPES(f_c.scalar_type(), "polar_decomp_3x3_cpu", [&]() {
    const scalar_t* __restrict__ fp = f_c.data_ptr<scalar_t>();
    scalar_t* __restrict__ rp = out.data_ptr<scalar_t>();
    at::parallel_for(0, n, 4096, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        double fin[9], rout[9];
        for (int k = 0; k < 9; ++k) fin[k] = static_cast<double>(fp[i * 9 + k]);
        polar_so3_3x3_double(fin, rout);
        for (int k = 0; k < 9; ++k) rp[i * 9 + k] = static_cast<scalar_t>(rout[k]);
      }
    });
  });
  return out;
}

torch::Tensor sym3x3_ppd_reorient_cpu(
    const torch::Tensor& sym6,
    const torch::Tensor& f_mat,
    bool from_log_domain) {
  TORCH_CHECK(sym6.dim() == 2 && sym6.size(1) == 6, "sym3x3_ppd_reorient_cpu expects sym6 (N, 6)");
  TORCH_CHECK(f_mat.dim() == 3 && f_mat.size(1) == 3 && f_mat.size(2) == 3, "f_mat must be (N|1, 3, 3)");
  const int64_t n_pts = sym6.size(0);
  const int64_t n_f = f_mat.size(0);
  TORCH_CHECK(n_f == n_pts || n_f == 1, "f_mat first dim must be N or 1");

  auto s_c = sym6.to(torch::kFloat64).cpu().contiguous();
  auto f_c = f_mat.to(torch::kFloat64).cpu().contiguous();
  auto out = torch::zeros({n_pts, 6}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  if (n_pts == 0) {
    return out;
  }

  const double* __restrict__ sp = s_c.data_ptr<double>();
  const double* __restrict__ fp = f_c.data_ptr<double>();
  float* __restrict__ op = out.data_ptr<float>();

  at::parallel_for(0, n_pts, 4096, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const double* s = sp + i * 6;
      if (s[0] == 0.0 && s[1] == 0.0 && s[2] == 0.0 && s[3] == 0.0 && s[4] == 0.0 && s[5] == 0.0) {
        continue;
      }
      const double D[3][3] = {
          {s[0], s[1], s[2]},
          {s[1], s[3], s[4]},
          {s[2], s[4], s[5]}};
      double w_asc[3], V[3][3];
      sym3x3_jacobi_eigen(D, w_asc, V);
      if (from_log_domain) {
        w_asc[0] = std::exp(w_asc[0]);
        w_asc[1] = std::exp(w_asc[1]);
        w_asc[2] = std::exp(w_asc[2]);
      }

      const double l1 = w_asc[2], l2 = w_asc[1], l3 = w_asc[0];
      const double e1[3] = {V[0][2], V[1][2], V[2][2]};
      const double e2[3] = {V[0][1], V[1][1], V[2][1]};

      const double* F = fp + ((n_f == 1) ? 0 : (i * 9));
      const double fe1[3] = {
          F[0] * e1[0] + F[1] * e1[1] + F[2] * e1[2],
          F[3] * e1[0] + F[4] * e1[1] + F[5] * e1[2],
          F[6] * e1[0] + F[7] * e1[1] + F[8] * e1[2]};
      const double n1_norm = std::sqrt(fe1[0] * fe1[0] + fe1[1] * fe1[1] + fe1[2] * fe1[2]);
      double n1[3];
      if (n1_norm > 1e-12) {
        n1[0] = fe1[0] / n1_norm; n1[1] = fe1[1] / n1_norm; n1[2] = fe1[2] / n1_norm;
      } else {
        n1[0] = e1[0]; n1[1] = e1[1]; n1[2] = e1[2];
      }

      const double fe2[3] = {
          F[0] * e2[0] + F[1] * e2[1] + F[2] * e2[2],
          F[3] * e2[0] + F[4] * e2[1] + F[5] * e2[2],
          F[6] * e2[0] + F[7] * e2[1] + F[8] * e2[2]};
      const double dot21 = fe2[0] * n1[0] + fe2[1] * n1[1] + fe2[2] * n1[2];
      const double n2_raw[3] = {fe2[0] - dot21 * n1[0], fe2[1] - dot21 * n1[1], fe2[2] - dot21 * n1[2]};
      const double n2_norm = std::sqrt(n2_raw[0] * n2_raw[0] + n2_raw[1] * n2_raw[1] + n2_raw[2] * n2_raw[2]);
      double n2[3];
      if (n2_norm > 1e-12) {
        n2[0] = n2_raw[0] / n2_norm; n2[1] = n2_raw[1] / n2_norm; n2[2] = n2_raw[2] / n2_norm;
      } else {
        n2[0] = e2[0]; n2[1] = e2[1]; n2[2] = e2[2];
      }

      const double n3[3] = {
          n1[1] * n2[2] - n1[2] * n2[1],
          n1[2] * n2[0] - n1[0] * n2[2],
          n1[0] * n2[1] - n1[1] * n2[0]};

      // D_rot = l1 * n1 n1^T + l2 * n2 n2^T + l3 * n3 n3^T
      float* dst = op + i * 6;
      dst[0] = static_cast<float>(l1 * n1[0] * n1[0] + l2 * n2[0] * n2[0] + l3 * n3[0] * n3[0]);
      dst[1] = static_cast<float>(l1 * n1[0] * n1[1] + l2 * n2[0] * n2[1] + l3 * n3[0] * n3[1]);
      dst[2] = static_cast<float>(l1 * n1[0] * n1[2] + l2 * n2[0] * n2[2] + l3 * n3[0] * n3[2]);
      dst[3] = static_cast<float>(l1 * n1[1] * n1[1] + l2 * n2[1] * n2[1] + l3 * n3[1] * n3[1]);
      dst[4] = static_cast<float>(l1 * n1[1] * n1[2] + l2 * n2[1] * n2[2] + l3 * n3[1] * n3[2]);
      dst[5] = static_cast<float>(l1 * n1[2] * n1[2] + l2 * n2[2] * n2[2] + l3 * n3[2] * n3[2]);
    }
  });
  return out;
}

torch::Tensor sym3x3_log_encode_cpu(const torch::Tensor& sym6) {
  TORCH_CHECK(sym6.dim() == 2 && sym6.size(1) == 6, "sym3x3_log_encode_cpu expects (N, 6)");
  const int64_t n_pts = sym6.size(0);
  auto s_c = sym6.to(torch::kFloat64).cpu().contiguous();
  auto out = torch::zeros({n_pts, 6}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  if (n_pts == 0) {
    return out;
  }

  const double* __restrict__ sp = s_c.data_ptr<double>();
  float* __restrict__ op = out.data_ptr<float>();

  at::parallel_for(0, n_pts, 4096, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const double* s = sp + i * 6;
      if (!(s[0] > 0.0 && s[3] > 0.0 && s[5] > 0.0)) {
        continue;
      }
      const double D[3][3] = {
          {s[0], s[1], s[2]},
          {s[1], s[3], s[4]},
          {s[2], s[4], s[5]}};
      double w[3], V[3][3];
      sym3x3_jacobi_eigen(D, w, V);
      const double lw0 = std::log(std::max(w[0], 1e-10));
      const double lw1 = std::log(std::max(w[1], 1e-10));
      const double lw2 = std::log(std::max(w[2], 1e-10));

      float* dst = op + i * 6;
      dst[0] = static_cast<float>(lw0 * V[0][0] * V[0][0] + lw1 * V[0][1] * V[0][1] + lw2 * V[0][2] * V[0][2]);
      dst[1] = static_cast<float>(lw0 * V[0][0] * V[1][0] + lw1 * V[0][1] * V[1][1] + lw2 * V[0][2] * V[1][2]);
      dst[2] = static_cast<float>(lw0 * V[0][0] * V[2][0] + lw1 * V[0][1] * V[2][1] + lw2 * V[0][2] * V[2][2]);
      dst[3] = static_cast<float>(lw0 * V[1][0] * V[1][0] + lw1 * V[1][1] * V[1][1] + lw2 * V[1][2] * V[1][2]);
      dst[4] = static_cast<float>(lw0 * V[1][0] * V[2][0] + lw1 * V[1][1] * V[2][1] + lw2 * V[1][2] * V[2][2]);
      dst[5] = static_cast<float>(lw0 * V[2][0] * V[2][0] + lw1 * V[2][1] * V[2][1] + lw2 * V[2][2] * V[2][2]);
    }
  });
  return out;
}

}  // namespace syntx_aot
