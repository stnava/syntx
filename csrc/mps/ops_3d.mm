#ifdef SYNTX_WITH_MPS

#include "../syntx_ops.h"
#include "mps_common.h"

namespace syntx_aot {

namespace {

static const char* kOpsMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

// ============================================================================
// 1. Separable 3D Gaussian Forward & Adjoint Backward on (B_eff, Z, Y, X, C_eff)
// ============================================================================
// info: [B_eff, Z, Y, X, C_eff, axis (0=Z,1=Y,2=X), ksize, mode_code (0=rep,1=const), is_bwd]
kernel void sep_gauss_3d_axis(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* kptr [[buffer(2)]],
    constant int* info [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    const int B = info[0], Z = info[1], Y = info[2], X = info[3], C = info[4];
    const int axis = info[5], ksz = info[6], mode_code = info[7], is_bwd = info[8];
    const long total = (long)B * Z * Y * X * C;
    if ((long)tid >= total) return;

    long rem = (long)tid;
    const int c = int(rem % C); rem /= C;
    const int x = int(rem % X); rem /= X;
    const int y = int(rem % Y); rem /= Y;
    const int z = int(rem % Z); rem /= Z;
    const int b = int(rem);

    const int N = (axis == 0) ? Z : ((axis == 1) ? Y : X);
    const int j = (axis == 0) ? z : ((axis == 1) ? y : x);
    const long st = (axis == 0) ? ((long)Y * X * C) : ((axis == 1) ? ((long)X * C) : (long)C);
    const long base = (long)tid - (long)j * st;
    const int R = ksz / 2;

    float acc = 0.0f;
    if (!is_bwd || mode_code == 1) {
        for (int k = -R; k <= R; ++k) {
            int s = is_bwd ? (j - k) : (j + k);
            if (mode_code == 0) {
                s = clamp(s, 0, N - 1);
                acc += kptr[k + R] * src[base + (long)s * st];
            } else if (s >= 0 && s < N) {
                acc += kptr[k + R] * src[base + (long)s * st];
            }
        }
    } else {
        for (int k = -R; k <= R; ++k) {
            int i = j - k;
            if (i >= 0 && i < N) {
                acc += kptr[k + R] * src[base + (long)i * st];
            }
        }
        if (j == 0) {
            int imax = min(N, R);
            for (int i = 0; i < imax; ++i) {
                float wsum = 0.0f;
                for (int k = -R; k <= -i - 1; ++k) wsum += kptr[k + R];
                acc += wsum * src[base + (long)i * st];
            }
        }
        if (j == N - 1) {
            int imin = max(0, N - R);
            for (int i = imin; i < N; ++i) {
                float wsum = 0.0f;
                for (int k = N - i; k <= R; ++k) wsum += kptr[k + R];
                acc += wsum * src[base + (long)i * st];
            }
        }
    }
    dst[tid] = acc;
}

// ============================================================================
// 2. Deterministic Grid Sample Backward (Limb-Split Q47 Int32 Atomics, Zero Sync)
// ============================================================================
inline float fixed_scale_mps(float vmax) {
    return exp2(floor(log2(2147483392.0f / max(vmax, 1e-20f))));
}

inline void add_fixed_mps(device atomic_uint* lo, device atomic_int* hi, uint idx, float v, float scale) {
    int q = (int)rint(v * scale);
    if (q == 0) return;
    uint a = (uint)(q & 0xFFFF);
    int b = q >> 16;
    if (a) atomic_fetch_add_explicit(lo + idx, a, memory_order_relaxed);
    if (b) atomic_fetch_add_explicit(hi + idx, b, memory_order_relaxed);
}

kernel void fixed_to_float_mps(
    device const uint* lo [[buffer(0)]],
    device const int* hi [[buffer(1)]],
    device const float* scale_buf [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int* n_ptr [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if ((int)i >= n_ptr[0]) return;
    const float vmax = scale_buf[0];
    const long t = ((long)hi[i] << 16) + (long)lo[i];
    out[i] = isfinite(vmax) ? ((vmax == 0.0f) ? 0.0f : (float)t / fixed_scale_mps(vmax)) : NAN;
}

inline float unnorm_mps(float g, int size, bool border, thread float& du) {
    float u = (g + 1.0f) * 0.5f * (float)(size - 1);
    du = 0.5f * (float)(size - 1);
    if (border) {
        if (!(u > 0.0f && u < (float)(size - 1))) du = 0.0f;
        u = clamp(u, 0.0f, (float)(size - 1));
    }
    return u;
}

kernel void gs3d_bwd_aot(
    device const float* inp [[buffer(0)]],
    device const float* grid [[buffer(1)]],
    device const float* gout [[buffer(2)]],
    device const float* scale_buf [[buffer(3)]],
    device float* ggrid [[buffer(4)]],
    device atomic_uint* lo [[buffer(5)]],
    device atomic_int* hi [[buffer(6)]],
    constant int* dims [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    const int B = dims[0], C = dims[1], D = dims[2], H = dims[3], W = dims[4], N = dims[5];
    const bool border = dims[6] != 0, need_in = dims[7] != 0, need_grid = dims[8] != 0;
    if ((int)tid >= B * N) return;
    const int b = (int)tid / N, p = (int)tid - b * N;
    const float scale = fixed_scale_mps(scale_buf[0]);
    float dux, duy, duz;
    const float ux = unnorm_mps(grid[tid * 3 + 0], W, border, dux);
    const float uy = unnorm_mps(grid[tid * 3 + 1], H, border, duy);
    const float uz = unnorm_mps(grid[tid * 3 + 2], D, border, duz);
    const float fx0 = floor(ux), fy0 = floor(uy), fz0 = floor(uz);
    const int x0 = (int)fx0, y0 = (int)fy0, z0 = (int)fz0;
    const float fx = ux - fx0, fy = uy - fy0, fz = uz - fz0;
    const long HW = (long)H * W, DHW = (long)D * HW;
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    for (int c = 0; c < 8; ++c) {
        const int hx = c & 1, hy = (c >> 1) & 1, hz = (c >> 2) & 1;
        const int ix = x0 + hx, iy = y0 + hy, iz = z0 + hz;
        if (ix < 0 || ix >= W || iy < 0 || iy >= H || iz < 0 || iz >= D) continue;
        const float wx = hx ? fx : 1.0f - fx, wy = hy ? fy : 1.0f - fy, wz = hz ? fz : 1.0f - fz;
        const float sx = hx ? 1.0f : -1.0f, sy = hy ? 1.0f : -1.0f, sz = hz ? 1.0f : -1.0f;
        const float w = wx * wy * wz;
        const long vox = (long)iz * HW + (long)iy * W + ix;
        float gv = 0.0f;
        for (int ch = 0; ch < C; ++ch) {
            const long bc = (long)(b * C + ch);
            const float go = gout[bc * N + p];
            if (need_grid) gv += go * inp[bc * DHW + vox];
            if (need_in) add_fixed_mps(lo, hi, (uint)(bc * DHW + vox), go * w, scale);
        }
        if (need_grid) {
            gx += gv * sx * wy * wz;
            gy += gv * wx * sy * wz;
            gz += gv * wx * wy * sz;
        }
    }
    if (need_grid) {
        ggrid[tid * 3 + 0] = gx * dux;
        ggrid[tid * 3 + 1] = gy * duy;
        ggrid[tid * 3 + 2] = gz * duz;
    }
}

kernel void gs2d_bwd_aot(
    device const float* inp [[buffer(0)]],
    device const float* grid [[buffer(1)]],
    device const float* gout [[buffer(2)]],
    device const float* scale_buf [[buffer(3)]],
    device float* ggrid [[buffer(4)]],
    device atomic_uint* lo [[buffer(5)]],
    device atomic_int* hi [[buffer(6)]],
    constant int* dims [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    const int B = dims[0], C = dims[1], H = dims[3], W = dims[4], N = dims[5];
    const bool border = dims[6] != 0, need_in = dims[7] != 0, need_grid = dims[8] != 0;
    if ((int)tid >= B * N) return;
    const int b = (int)tid / N, p = (int)tid - b * N;
    const float scale = fixed_scale_mps(scale_buf[0]);
    float dux, duy;
    const float ux = unnorm_mps(grid[tid * 2 + 0], W, border, dux);
    const float uy = unnorm_mps(grid[tid * 2 + 1], H, border, duy);
    const float fx0 = floor(ux), fy0 = floor(uy);
    const int x0 = (int)fx0, y0 = (int)fy0;
    const float fx = ux - fx0, fy = uy - fy0;
    const long HW = (long)H * W;
    float gx = 0.0f, gy = 0.0f;
    for (int c = 0; c < 4; ++c) {
        const int hx = c & 1, hy = (c >> 1) & 1;
        const int ix = x0 + hx, iy = y0 + hy;
        if (ix < 0 || ix >= W || iy < 0 || iy >= H) continue;
        const float wx = hx ? fx : 1.0f - fx, wy = hy ? fy : 1.0f - fy;
        const float sx = hx ? 1.0f : -1.0f, sy = hy ? 1.0f : -1.0f;
        const long vox = (long)iy * W + ix;
        float gv = 0.0f;
        for (int ch = 0; ch < C; ++ch) {
            const long bc = (long)(b * C + ch);
            const float go = gout[bc * N + p];
            if (need_grid) gv += go * inp[bc * HW + vox];
            if (need_in) add_fixed_mps(lo, hi, (uint)(bc * HW + vox), go * wx * wy, scale);
        }
        if (need_grid) {
            gx += gv * sx * wy;
            gy += gv * wx * sy;
        }
    }
    if (need_grid) {
        ggrid[tid * 2 + 0] = gx * dux;
        ggrid[tid * 2 + 1] = gy * duy;
    }
}

// ============================================================================
// 3. Unser (1993) O(N) IIR B-Spline Prefilter & Windowed-Sinc / B-Spline Sample
// ============================================================================
// info: [BC, Z, Y, X, axis (0=X,1=Y,2=Z)]
kernel void unser_bspline_iir_axis(
    device float* data [[buffer(0)]],
    constant int* info [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    const int BC = info[0], Z = info[1], Y = info[2], X = info[3], axis = info[4];
    const int N = (axis == 0) ? X : ((axis == 1) ? Y : Z);
    const int n_lines = (axis == 0) ? (BC * Z * Y) : ((axis == 1) ? (BC * Z * X) : (BC * Y * X));
    if ((int)tid >= n_lines || N <= 1) return;

    long base = 0, st = 1;
    if (axis == 0) {
        base = (long)tid * X;
        st = 1;
    } else if (axis == 1) {
        int bcz = (int)tid / X;
        int x = (int)tid - bcz * X;
        base = (long)bcz * Y * X + x;
        st = X;
    } else {
        int bc = (int)tid / (Y * X);
        int yx = (int)tid - bc * (Y * X);
        base = (long)bc * Z * Y * X + yx;
        st = (long)Y * X;
    }

    const float z1 = -0.2679491924311227f;  // sqrt(3) - 2
    for (int k = 0; k < N; ++k) data[base + k * st] *= 6.0f;

    const int m = N - 1;
    float cp0 = 0.0f;
    if (m <= 24) {
        int per = 2 * m;
        float z_pow = 1.0f;
        for (int k = 0; k < per; ++k) {
            int idx = (k < N) ? k : (per - k);
            cp0 += z_pow * data[base + idx * st];
            z_pow *= z1;
        }
        cp0 /= (1.0f - z_pow);
    } else {
        int kmax = min(m, 24);
        cp0 = data[base];
        float z_pow = z1;
        for (int k = 1; k <= kmax; ++k) {
            cp0 += z_pow * data[base + k * st];
            z_pow *= z1;
        }
    }

    data[base] = cp0;
    for (int k = 1; k < N; ++k) {
        data[base + k * st] = data[base + k * st] + z1 * data[base + (k - 1) * st];
    }
    const float tail_c = z1 / (z1 * z1 - 1.0f);
    data[base + (N - 1) * st] = tail_c * (data[base + (N - 1) * st] + z1 * data[base + (N - 2) * st]);
    for (int k = N - 2; k >= 0; --k) {
        data[base + k * st] = z1 * (data[base + (k + 1) * st] - data[base + k * st]);
    }
}

// info: [B, C, Z, Y, X, n_pts, b_grid, window_kind, radius, check_inside]
kernel void windowed_sinc_3d_mps(
    device const float* vol [[buffer(0)]],
    device const float* cidx [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int* info [[buffer(3)]],
    constant float* fparams [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    const int B = info[0], C = info[1], Z = info[2], Y = info[3], X = info[4];
    const int n_pts = info[5], b_grid = info[6], kind = info[7], R = info[8], check_in = info[9];
    if ((int)tid >= B * n_pts) return;
    const int b = (int)tid / n_pts;
    const int p = (int)tid - b * n_pts;
    const int bg = (b_grid == 1) ? 0 : b;
    const float def_val = fparams[0];

    const float cx = cidx[(bg * n_pts + p) * 3 + 0];
    const float cy = cidx[(bg * n_pts + p) * 3 + 1];
    const float cz = cidx[(bg * n_pts + p) * 3 + 2];

    if (check_in) {
        bool inside = (cx >= -0.50001f && cx < float(X) - 0.50001f) &&
                      (cy >= -0.50001f && cy < float(Y) - 0.50001f) &&
                      (cz >= -0.50001f && cz < float(Z) - 0.50001f);
        if (!inside) {
            for (int ch = 0; ch < C; ++ch) out[((long)b * C + ch) * n_pts + p] = def_val;
            return;
        }
    }

    const int win_sz = 2 * R;
    const float pi_f = 3.14159265358979323846f;
    const float inv_r = 1.0f / float(R);
    const float pi_r = pi_f * inv_r;

    float c_arr[3] = {cx, cy, cz};
    int b_arr[3];
    float w_arr[3][16];
    for (int d = 0; d < 3; ++d) {
        float bf = floor(c_arr[d]);
        b_arr[d] = (int)bf;
        float dist = c_arr[d] - bf;
        if (dist == 0.0f) {
            for (int i = 0; i < win_sz; ++i) w_arr[d][i] = (i == R - 1) ? 1.0f : 0.0f;
        } else {
            float x = dist + float(R);
            for (int i = 0; i < win_sz; ++i) {
                x -= 1.0f;
                float sinc = (x == 0.0f) ? 1.0f : (sin(pi_f * x) / (pi_f * x));
                float win = 1.0f;
                if (kind == 0) win = 0.54f + 0.46f * cos(x * pi_r);
                else if (kind == 1) win = cos(x * 0.5f * pi_r);
                else if (kind == 2) win = 1.0f - (x * x) * (inv_r * inv_r);
                else if (kind == 3) { float z = x * pi_r; win = (x == 0.0f) ? 1.0f : (sin(z) / z); }
                else win = 0.42f + 0.5f * cos(x * pi_r) + 0.08f * cos(2.0f * x * pi_r);
                w_arr[d][i] = win * sinc;
            }
        }
    }

    const long YX = (long)Y * X, ZYX = (long)Z * YX;
    for (int ch = 0; ch < C; ++ch) {
        device const float* v_ch = vol + ((long)b * C + ch) * ZYX;
        float acc_z = 0.0f;
        for (int kz = 0; kz < win_sz; ++kz) {
            int iz = b_arr[2] + 1 - R + kz;
            if (iz < 0 || iz >= Z) continue;
            float acc_y = 0.0f;
            for (int ky = 0; ky < win_sz; ++ky) {
                int iy = b_arr[1] + 1 - R + ky;
                if (iy < 0 || iy >= Y) continue;
                float acc_x = 0.0f;
                for (int kx = 0; kx < win_sz; ++kx) {
                    int ix = b_arr[0] + 1 - R + kx;
                    if (ix >= 0 && ix < X) acc_x += w_arr[0][kx] * v_ch[(long)iz * YX + (long)iy * X + ix];
                }
                acc_y += w_arr[1][ky] * acc_x;
            }
            acc_z += w_arr[2][kz] * acc_y;
        }
        out[((long)b * C + ch) * n_pts + p] = acc_z;
    }
}

// ============================================================================
// 4. Analytical 3x3 Polar Decomposition (SO(3)) & Symmetric 3x3 PPD Reorient
// ============================================================================
inline void sym3x3_jacobi_f(thread const float A_in[3][3], thread float w_asc[3], thread float V[3][3]) {
    float a00 = A_in[0][0], a01 = A_in[0][1], a02 = A_in[0][2];
    float a11 = A_in[1][1], a12 = A_in[1][2], a22 = A_in[2][2];
    V[0][0] = 1.0f; V[0][1] = 0.0f; V[0][2] = 0.0f;
    V[1][0] = 0.0f; V[1][1] = 1.0f; V[1][2] = 0.0f;
    V[2][0] = 0.0f; V[2][1] = 0.0f; V[2][2] = 1.0f;

    for (int sw = 0; sw < 6; ++sw) {
        if (fabs(a01) + fabs(a02) + fabs(a12) <= 1e-7f * (fabs(a00) + fabs(a11) + fabs(a22))) break;
        // (0, 1)
        if (fabs(a01) > 1e-7f * (fabs(a00) + fabs(a11))) {
            float tau = (a11 - a00) / (2.0f * a01);
            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau))) : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));
            float c = rsqrt(1.0f + t * t), s = t * c;
            a00 -= t * a01; a11 += t * a01; a01 = 0.0f;
            float r0 = a02, r1 = a12; a02 = c * r0 - s * r1; a12 = s * r0 + c * r1;
            for (int i = 0; i < 3; ++i) { float vp = V[i][0], vq = V[i][1]; V[i][0] = c * vp - s * vq; V[i][1] = s * vp + c * vq; }
        }
        // (0, 2)
        if (fabs(a02) > 1e-7f * (fabs(a00) + fabs(a22))) {
            float tau = (a22 - a00) / (2.0f * a02);
            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau))) : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));
            float c = rsqrt(1.0f + t * t), s = t * c;
            a00 -= t * a02; a22 += t * a02; a02 = 0.0f;
            float r0 = a01, r1 = a12; a01 = c * r0 - s * r1; a12 = s * r0 + c * r1;
            for (int i = 0; i < 3; ++i) { float vp = V[i][0], vq = V[i][2]; V[i][0] = c * vp - s * vq; V[i][2] = s * vp + c * vq; }
        }
        // (1, 2)
        if (fabs(a12) > 1e-7f * (fabs(a11) + fabs(a22))) {
            float tau = (a22 - a11) / (2.0f * a12);
            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau))) : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));
            float c = rsqrt(1.0f + t * t), s = t * c;
            a11 -= t * a12; a22 += t * a12; a12 = 0.0f;
            float r0 = a01, r1 = a02; a01 = c * r0 - s * r1; a02 = s * r0 + c * r1;
            for (int i = 0; i < 3; ++i) { float vp = V[i][1], vq = V[i][2]; V[i][1] = c * vp - s * vq; V[i][2] = s * vp + c * vq; }
        }
    }

    float d[3] = {a00, a11, a22};
    int o0 = 0, o1 = 1, o2 = 2;
    if (d[o0] > d[o1]) { int t = o0; o0 = o1; o1 = t; }
    if (d[o1] > d[o2]) { int t = o1; o1 = o2; o2 = t; }
    if (d[o0] > d[o1]) { int t = o0; o0 = o1; o1 = t; }
    int ord[3] = {o0, o1, o2};
    float Vs[3][3];
    for (int k = 0; k < 3; ++k) {
        w_asc[k] = d[ord[k]];
        for (int i = 0; i < 3; ++i) Vs[i][k] = V[i][ord[k]];
    }
    for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) V[i][k] = Vs[i][k];
}

kernel void polar_so3_3x3_mps(
    device const float* F_all [[buffer(0)]],
    device float* R_all [[buffer(1)]],
    constant int* n_ptr [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if ((int)tid >= n_ptr[0]) return;
    device const float* F = F_all + (long)tid * 9;
    device float* R = R_all + (long)tid * 9;

    float fn2 = 0.0f;
    for (int i = 0; i < 9; ++i) fn2 += F[i] * F[i];
    if (fn2 <= 1e-24f) {
        R[0]=1; R[1]=0; R[2]=0; R[3]=0; R[4]=1; R[5]=0; R[6]=0; R[7]=0; R[8]=1;
        return;
    }

    float detF = F[0]*(F[4]*F[8]-F[5]*F[7]) - F[1]*(F[3]*F[8]-F[5]*F[6]) + F[2]*(F[3]*F[7]-F[4]*F[6]);
    if (detF > 1e-2f * fn2 * sqrt(fn2)) {
        float X[9];
        for (int i = 0; i < 9; ++i) X[i] = F[i];
        for (int it = 0; it < 6; ++it) {
            float C[9];
            C[0] = X[4]*X[8] - X[5]*X[7]; C[1] = X[5]*X[6] - X[3]*X[8]; C[2] = X[3]*X[7] - X[4]*X[6];
            C[3] = X[2]*X[7] - X[1]*X[8]; C[4] = X[0]*X[8] - X[2]*X[6]; C[5] = X[1]*X[6] - X[0]*X[7];
            C[6] = X[1]*X[5] - X[2]*X[4]; C[7] = X[2]*X[3] - X[0]*X[5]; C[8] = X[0]*X[4] - X[1]*X[3];
            float detX = X[0]*C[0] + X[1]*C[1] + X[2]*C[2];
            if (detX <= 1e-16f) break;
            float inv_d = 1.0f / detX;
            float xn2 = 0.0f, in2 = 0.0f, Xi[9];
            for (int i = 0; i < 9; ++i) { Xi[i] = C[i] * inv_d; xn2 += X[i]*X[i]; in2 += Xi[i]*Xi[i]; }
            float gam = sqrt(sqrt(in2 / xn2)), igam = 1.0f / gam;
            for (int i = 0; i < 9; ++i) X[i] = 0.5f * (gam * X[i] + igam * Xi[i]);
        }
        float detX = X[0]*(X[4]*X[8]-X[5]*X[7]) - X[1]*(X[3]*X[8]-X[5]*X[6]) + X[2]*(X[3]*X[7]-X[4]*X[6]);
        if (fabs(detX - 1.0f) < 1e-3f) {
            for (int i = 0; i < 9; ++i) R[i] = X[i];
            return;
        }
    }

    float FTF[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            FTF[i][j] = F[i]*F[j] + F[3+i]*F[3+j] + F[6+i]*F[6+j];
    float w_asc[3], Va[3][3];
    sym3x3_jacobi_f(FTF, w_asc, Va);
    float V[3][3], sig0 = sqrt(max(0.0f, w_asc[2])), sig1 = sqrt(max(0.0f, w_asc[1]));
    for (int i = 0; i < 3; ++i) { V[i][0] = Va[i][2]; V[i][1] = Va[i][1]; V[i][2] = Va[i][0]; }
    float detV = V[0][0]*(V[1][1]*V[2][2]-V[1][2]*V[2][1]) - V[0][1]*(V[1][0]*V[2][2]-V[1][2]*V[2][0]) + V[0][2]*(V[1][0]*V[2][1]-V[1][1]*V[2][0]);
    if (detV < 0.0f) { V[0][2] = -V[0][2]; V[1][2] = -V[1][2]; V[2][2] = -V[2][2]; }

    float B0[3], B1[3];
    for (int i = 0; i < 3; ++i) {
        B0[i] = F[i*3+0]*V[0][0] + F[i*3+1]*V[1][0] + F[i*3+2]*V[2][0];
        B1[i] = F[i*3+0]*V[0][1] + F[i*3+1]*V[1][1] + F[i*3+2]*V[2][1];
    }
    float eps = 1e-6f * sqrt(fn2);
    float3 u0 = (sig0 > eps) ? normalize(float3(B0[0], B0[1], B0[2])) : float3(1, 0, 0);
    float3 u1;
    float3 t1 = float3(B1[0], B1[1], B1[2]) - dot(float3(B1[0], B1[1], B1[2]), u0) * u0;
    if (sig1 > eps && length(t1) > 1e-6f) {
        u1 = normalize(t1);
    } else {
        float3 ax = (fabs(u0.x) < 0.8f) ? float3(1, 0, 0) : float3(0, 1, 0);
        u1 = normalize(ax - dot(ax, u0) * u0);
    }
    float3 u2 = cross(u0, u1);
    float U[3][3] = {{u0.x, u1.x, u2.x}, {u0.y, u1.y, u2.y}, {u0.z, u1.z, u2.z}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            R[i*3+j] = U[i][0]*V[j][0] + U[i][1]*V[j][1] + U[i][2]*V[j][2];
}

// info: [n_pts, n_f, from_log]
kernel void sym3x3_ppd_mps(
    device const float* sym6 [[buffer(0)]],
    device const float* f_mat [[buffer(1)]],
    device float* out6 [[buffer(2)]],
    constant int* info [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    const int n_pts = info[0], n_f = info[1], from_log = info[2];
    if ((int)tid >= n_pts) return;
    device const float* s = sym6 + (long)tid * 6;
    device float* dst = out6 + (long)tid * 6;
    if (s[0]==0.0f && s[1]==0.0f && s[2]==0.0f && s[3]==0.0f && s[4]==0.0f && s[5]==0.0f) {
        for (int k = 0; k < 6; ++k) dst[k] = 0.0f;
        return;
    }
    float D[3][3] = {{s[0], s[1], s[2]}, {s[1], s[3], s[4]}, {s[2], s[4], s[5]}};
    float w[3], V[3][3];
    sym3x3_jacobi_f(D, w, V);
    if (from_log) { w[0] = exp(w[0]); w[1] = exp(w[1]); w[2] = exp(w[2]); }
    float l1 = w[2], l2 = w[1], l3 = w[0];
    float3 e1 = float3(V[0][2], V[1][2], V[2][2]);
    float3 e2 = float3(V[0][1], V[1][1], V[2][1]);
    device const float* F = f_mat + ((n_f == 1) ? 0 : ((long)tid * 9));
    float3 fe1 = float3(F[0]*e1.x + F[1]*e1.y + F[2]*e1.z, F[3]*e1.x + F[4]*e1.y + F[5]*e1.z, F[6]*e1.x + F[7]*e1.y + F[8]*e1.z);
    float3 n1 = (length(fe1) > 1e-12f) ? normalize(fe1) : e1;
    float3 fe2 = float3(F[0]*e2.x + F[1]*e2.y + F[2]*e2.z, F[3]*e2.x + F[4]*e2.y + F[5]*e2.z, F[6]*e2.x + F[7]*e2.y + F[8]*e2.z);
    float3 n2r = fe2 - dot(fe2, n1) * n1;
    float3 n2 = (length(n2r) > 1e-12f) ? normalize(n2r) : e2;
    float3 n3 = cross(n1, n2);
    dst[0] = l1*n1.x*n1.x + l2*n2.x*n2.x + l3*n3.x*n3.x;
    dst[1] = l1*n1.x*n1.y + l2*n2.x*n2.y + l3*n3.x*n3.y;
    dst[2] = l1*n1.x*n1.z + l2*n2.x*n2.z + l3*n3.x*n3.z;
    dst[3] = l1*n1.y*n1.y + l2*n2.y*n2.y + l3*n3.y*n3.y;
    dst[4] = l1*n1.y*n1.z + l2*n2.y*n2.z + l3*n3.y*n3.z;
    dst[5] = l1*n1.z*n1.z + l2*n2.z*n2.z + l3*n3.z*n3.z;
}

// ============================================================================
// 5. Atomic-Free Pull-Gather JLF Overlapping Patch Vote on MPSStream
// ============================================================================
// info: [M, K, num_classes, n0, n1, n2, E0, E1, E2, margin, rad, n_off]
kernel void jlf_patch_vote_3d_mps(
    device const int* labels_ext [[buffer(0)]],
    device const int* off_ids [[buffer(1)]],
    device const int* offsets [[buffer(2)]],
    device const float* w_full [[buffer(3)]],
    device const long* didx [[buffer(4)]],
    device float* p_out [[buffer(5)]],
    constant int* info [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    const int M = info[0], K = info[1], num_classes = info[2];
    if ((int)tid >= M) return;
    const int n0 = info[3], n1 = info[4], n2 = info[5];
    const int E0 = info[6], E1 = info[7], E2 = info[8];
    const int margin = info[9], rad = info[10];

    const long s_s0 = (long)n1 * n2;
    const long n_sub = (long)n0 * s_s0;
    const long e_s0 = (long)E1 * E2;
    const long e_vol = (long)E0 * e_s0;

    const long v = didx[tid];
    const int x0 = int(v / s_s0);
    const long rem = v - (long)x0 * s_s0;
    const int x1 = int(rem / n2);
    const int x2 = int(rem - (long)x1 * n2);
    const long base = (long)(x0 + margin) * e_s0 + (long)(x1 + margin) * E2 + (x2 + margin);

    device float* p_row = p_out + (long)tid * num_classes;
    for (int d0 = max(-rad, -x0); d0 <= min(rad, n0 - 1 - x0); ++d0) {
        const long xf0 = (long)(x0 + d0) * s_s0;
        for (int d1 = max(-rad, -x1); d1 <= min(rad, n1 - 1 - x1); ++d1) {
            const long xf01 = xf0 + (long)(x1 + d1) * n2;
            for (int d2 = max(-rad, -x2); d2 <= min(rad, n2 - 1 - x2); ++d2) {
                const long xf = xf01 + (x2 + d2);
                for (int k = 0; k < K; ++k) {
                    const float w = w_full[(long)k * n_sub + xf];
                    const int oi = off_ids[(long)k * n_sub + xf];
                    const long sf = (long)offsets[oi*3+0]*e_s0 + (long)offsets[oi*3+1]*E2 + offsets[oi*3+2];
                    const int cls = labels_ext[(long)k * e_vol + base + sf];
                    if (cls >= 0 && cls < num_classes) p_row[cls] += w;
                }
            }
        }
    }
}
)MSL";

torch::Tensor run_sep_gauss_3d_mps(
    const torch::Tensor& grid,
    const c10::optional<torch::Tensor>& kz_opt,
    const c10::optional<torch::Tensor>& ky_opt,
    const c10::optional<torch::Tensor>& kx_opt,
    bool channels_last,
    int64_t mode_code,
    bool is_bwd) {
  TORCH_CHECK(grid.is_mps() && grid.dim() == 5 && grid.scalar_type() == torch::kFloat32,
              "separable_gaussian_3d_mps expects float32 5D MPS tensor");
  auto cur = grid.contiguous();
  if (cur.numel() == 0) return cur.clone();

  const int B_eff = static_cast<int>(channels_last ? cur.size(0) : (cur.size(0) * cur.size(1)));
  const int Z = static_cast<int>(channels_last ? cur.size(1) : cur.size(2));
  const int Y = static_cast<int>(channels_last ? cur.size(2) : cur.size(3));
  const int X = static_cast<int>(channels_last ? cur.size(3) : cur.size(4));
  const int C_eff = static_cast<int>(channels_last ? cur.size(4) : 1);
  const NSUInteger total = static_cast<NSUInteger>(cur.numel());

  at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
  id<MTLComputePipelineState> pso = mps_detail::get_pso(stream->device(), "ops_3d", kOpsMslSource, "sep_gauss_3d_axis");

  auto run_axis = [&](int axis, const c10::optional<torch::Tensor>& k_opt) {
    if (!k_opt.has_value() || !k_opt->defined() || k_opt->numel() == 0) return;
    auto k_mps = k_opt->to(cur.device(), torch::kFloat32).contiguous();
    auto nxt = torch::empty_like(cur);
    const std::array<int, 9> info = {B_eff, Z, Y, X, C_eff, axis, static_cast<int>(k_mps.numel()), static_cast<int>(mode_code), is_bwd ? 1 : 0};
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        mps_detail::bind_tensor(enc, cur, 0);
        mps_detail::bind_tensor(enc, nxt, 1);
        mps_detail::bind_tensor(enc, k_mps, 2);
        [enc setBytes:info.data() length:9 * sizeof(int) atIndex:3];
        mps_detail::dispatch_1d(enc, pso, total);
      }
    });
    cur = nxt;
  };

  if (!is_bwd) {
    run_axis(0, kz_opt);
    run_axis(1, ky_opt);
    run_axis(2, kx_opt);
  } else {
    run_axis(2, kx_opt);
    run_axis(1, ky_opt);
    run_axis(0, kz_opt);
  }
  return cur;
}

}  // namespace

torch::Tensor separable_gaussian_3d_fwd_mps(
    const torch::Tensor& grid,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code) {
  return run_sep_gauss_3d_mps(grid, kz, ky, kx, channels_last, mode_code, false);
}

torch::Tensor separable_gaussian_3d_bwd_mps(
    const torch::Tensor& grad_out,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code) {
  return run_sep_gauss_3d_mps(grad_out, kz, ky, kx, channels_last, mode_code, true);
}

std::tuple<torch::Tensor, torch::Tensor> deterministic_grid_sample_bwd_mps(
    const torch::Tensor& grad_out,
    const torch::Tensor& input,
    const torch::Tensor& grid,
    int64_t padding_mode,
    bool need_input,
    bool need_grid) {
  const int64_t nd = input.dim() - 2;
  TORCH_CHECK(nd == 2 || nd == 3, "deterministic_grid_sample_bwd_mps supports 2D and 3D");
  const int64_t B = input.size(0);
  const int64_t C = input.size(1);
  const int64_t D = (nd == 3) ? input.size(2) : 1;
  const int64_t H = (nd == 3) ? input.size(3) : input.size(2);
  const int64_t W = (nd == 3) ? input.size(4) : input.size(3);
  const int64_t n_vox = D * H * W;
  const int64_t n_pts = grad_out.numel() / (B * C);
  TORCH_CHECK(B * C * n_vox < (1LL << 32), "deterministic_grid_sample_bwd_mps: input exceeds 32-bit voxel index");

  auto inp = input.detach().contiguous().to(torch::kFloat32);
  auto g = grid.detach().contiguous().to(torch::kFloat32);
  auto go = grad_out.detach().contiguous().to(torch::kFloat32);

  auto scale_buf = (go.numel() > 0) ? go.abs().amax().reshape({1}) : torch::zeros({1}, inp.options());
  auto ggrid = need_grid ? torch::empty_like(g) : torch::empty({1}, inp.options());
  const int64_t n_acc = need_input ? (B * C * n_vox) : 1;
  auto acc = torch::zeros({2 * n_acc}, torch::TensorOptions().dtype(torch::kInt32).device(input.device()));
  auto lo = acc.slice(0, 0, n_acc);
  auto hi = acc.slice(0, n_acc, 2 * n_acc);

  const std::array<int, 9> dims = {
      static_cast<int>(B), static_cast<int>(C), static_cast<int>(D), static_cast<int>(H),
      static_cast<int>(W), static_cast<int>(n_pts), (padding_mode == 1) ? 1 : 0,
      need_input ? 1 : 0, need_grid ? 1 : 0};

  at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
  id<MTLDevice> dev = stream->device();
  const char* kname = (nd == 3) ? "gs3d_bwd_aot" : "gs2d_bwd_aot";
  id<MTLComputePipelineState> pso_bwd = mps_detail::get_pso(dev, "ops_3d", kOpsMslSource, kname);
  id<MTLComputePipelineState> pso_f2f = need_input ? mps_detail::get_pso(dev, "ops_3d", kOpsMslSource, "fixed_to_float_mps") : nil;

  torch::Tensor grad_input, grad_grid;
  torch::Tensor out_f;
  if (need_input) {
    out_f = torch::empty({n_acc}, inp.options());
  }
  const int n_acc_i = static_cast<int>(n_acc);

  at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      mps_detail::bind_tensor(enc, inp, 0);
      mps_detail::bind_tensor(enc, g, 1);
      mps_detail::bind_tensor(enc, go, 2);
      mps_detail::bind_tensor(enc, scale_buf, 3);
      mps_detail::bind_tensor(enc, ggrid, 4);
      mps_detail::bind_tensor(enc, lo, 5);
      mps_detail::bind_tensor(enc, hi, 6);
      [enc setBytes:dims.data() length:9 * sizeof(int) atIndex:7];
      mps_detail::dispatch_1d(enc, pso_bwd, static_cast<NSUInteger>(B * n_pts));

      if (need_input) {
        mps_detail::bind_tensor(enc, lo, 0);
        mps_detail::bind_tensor(enc, hi, 1);
        mps_detail::bind_tensor(enc, scale_buf, 2);
        mps_detail::bind_tensor(enc, out_f, 3);
        [enc setBytes:&n_acc_i length:sizeof(int) atIndex:4];
        mps_detail::dispatch_1d(enc, pso_f2f, static_cast<NSUInteger>(n_acc));
      }
    }
  });

  if (need_input) {
    grad_input = out_f.view(input.sizes()).to(grad_out.scalar_type());
  }
  if (need_grid) {
    grad_grid = ggrid.view(grid.sizes()).to(grid.scalar_type());
  }
  return std::make_tuple(grad_input, grad_grid);
}

torch::Tensor bspline_prefilter_3d_iir_mps(
    const torch::Tensor& t_bcdhw,
    bool mirror_pad_2) {
  TORCH_CHECK(t_bcdhw.is_mps() && t_bcdhw.dim() == 5, "bspline_prefilter_3d_iir_mps expects 5D MPS tensor");
  auto c = t_bcdhw.to(torch::kFloat32).contiguous().clone();
  const int BC = static_cast<int>(c.size(0) * c.size(1));
  const int Z = static_cast<int>(c.size(2));
  const int Y = static_cast<int>(c.size(3));
  const int X = static_cast<int>(c.size(4));
  if (c.numel() == 0) return c;

  at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
  id<MTLComputePipelineState> pso = mps_detail::get_pso(stream->device(), "ops_3d", kOpsMslSource, "unser_bspline_iir_axis");

  at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      const int n_lines_arr[3] = {BC * Z * Y, BC * Z * X, BC * Y * X};
      const int lens[3] = {X, Y, Z};
      for (int ax = 0; ax < 3; ++ax) {
        if (lens[ax] <= 1) continue;
        const int info[5] = {BC, Z, Y, X, ax};
        mps_detail::bind_tensor(enc, c, 0);
        [enc setBytes:info length:5 * sizeof(int) atIndex:1];
        mps_detail::dispatch_1d(enc, pso, static_cast<NSUInteger>(n_lines_arr[ax]));
      }
    }
  });

  if (!mirror_pad_2) {
    return c.to(t_bcdhw.scalar_type());
  }

  auto mirror_idx = [](int64_t k, int64_t n) -> int64_t {
    if (n <= 1) return 0;
    const int64_t per = 2 * (n - 1);
    const int64_t m = std::abs(k) % per;
    return (m < n) ? m : (per - m);
  };
  for (int dim = 2; dim <= 4; ++dim) {
    const int64_t n = c.size(dim);
    std::vector<int64_t> idxs(static_cast<size_t>(n + 4));
    idxs[0] = mirror_idx(-2, n);
    idxs[1] = mirror_idx(-1, n);
    for (int64_t i = 0; i < n; ++i) idxs[i + 2] = i;
    idxs[n + 2] = mirror_idx(n, n);
    idxs[n + 3] = mirror_idx(n + 1, n);
    auto idx_t = torch::tensor(idxs, torch::TensorOptions().dtype(torch::kInt64).device(c.device()));
    c = c.index_select(dim, idx_t);
  }
  return c.contiguous().to(t_bcdhw.scalar_type());
}

torch::Tensor bspline_sample_cidx_3d_mps(
    const torch::Tensor& c_pad,
    const torch::Tensor& cidx_b,
    int64_t nx,
    int64_t ny,
    int64_t nz,
    bool check_inside,
    double defaultvalue,
    const c10::optional<torch::Tensor>& scales) {
  return bspline_sample_cidx_3d_cpu(
             c_pad.cpu(), cidx_b.cpu(), nx, ny, nz, check_inside, defaultvalue,
             scales.has_value() && scales->defined() ? c10::optional<torch::Tensor>(scales->cpu()) : c10::nullopt)
      .to(c_pad.device());
}

torch::Tensor windowed_sinc_sample_3d_mps(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    int64_t window_kind,
    int64_t radius,
    bool check_inside,
    double defaultvalue) {
  TORCH_CHECK(vol_bcdhw.is_mps() && vol_bcdhw.dim() == 5, "windowed_sinc_sample_3d_mps expects 5D MPS tensor");
  auto vol_c = vol_bcdhw.to(torch::kFloat32).contiguous();
  auto ci_3d = (cidx.dim() == 3) ? cidx.to(torch::kFloat32).contiguous()
                                 : cidx.to(torch::kFloat32).contiguous().view({1, -1, 3});
  const int B = static_cast<int>(vol_c.size(0));
  const int C = static_cast<int>(vol_c.size(1));
  const int Z = static_cast<int>(vol_c.size(2));
  const int Y = static_cast<int>(vol_c.size(3));
  const int X = static_cast<int>(vol_c.size(4));
  const int n_pts = static_cast<int>(ci_3d.size(1));
  const int b_grid = static_cast<int>(ci_3d.size(0));

  auto out = torch::empty({B, C, n_pts}, vol_c.options());
  if (n_pts == 0 || B * C == 0) return out.to(vol_bcdhw.scalar_type());

  const std::array<int, 10> info = {B, C, Z, Y, X, n_pts, b_grid, static_cast<int>(window_kind), static_cast<int>(radius), check_inside ? 1 : 0};
  const float def_f = static_cast<float>(defaultvalue);

  at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
  id<MTLComputePipelineState> pso = mps_detail::get_pso(stream->device(), "ops_3d", kOpsMslSource, "windowed_sinc_3d_mps");
  at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      mps_detail::bind_tensor(enc, vol_c, 0);
      mps_detail::bind_tensor(enc, ci_3d, 1);
      mps_detail::bind_tensor(enc, out, 2);
      [enc setBytes:info.data() length:10 * sizeof(int) atIndex:3];
      [enc setBytes:&def_f length:sizeof(float) atIndex:4];
      mps_detail::dispatch_1d(enc, pso, static_cast<NSUInteger>(B * n_pts));
    }
  });
  return out.to(vol_bcdhw.scalar_type());
}

torch::Tensor gaussian_sample_3d_mps(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    const torch::Tensor& sigma_vox_xyz,
    double alpha,
    bool check_inside,
    double defaultvalue) {
  return gaussian_sample_3d_cpu(vol_bcdhw.cpu(), cidx.cpu(), sigma_vox_xyz.cpu(), alpha, check_inside, defaultvalue)
      .to(vol_bcdhw.device());
}

torch::Tensor polar_decomp_3x3_mps(const torch::Tensor& F) {
  TORCH_CHECK(F.is_mps() && F.dim() >= 2 && F.size(-1) == 3 && F.size(-2) == 3,
              "polar_decomp_3x3_mps expects (..., 3, 3) MPS tensor");
  auto f_c = F.to(torch::kFloat32).contiguous();
  auto out = torch::empty_like(f_c);
  const int n = static_cast<int>(f_c.numel() / 9);
  if (n == 0) return out.to(F.scalar_type());

  at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
  id<MTLComputePipelineState> pso = mps_detail::get_pso(stream->device(), "ops_3d", kOpsMslSource, "polar_so3_3x3_mps");
  at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      mps_detail::bind_tensor(enc, f_c, 0);
      mps_detail::bind_tensor(enc, out, 1);
      [enc setBytes:&n length:sizeof(int) atIndex:2];
      mps_detail::dispatch_1d(enc, pso, static_cast<NSUInteger>(n));
    }
  });
  return out.to(F.scalar_type());
}

torch::Tensor sym3x3_ppd_reorient_mps(
    const torch::Tensor& sym6,
    const torch::Tensor& f_mat,
    bool from_log_domain) {
  auto s_c = sym6.to(torch::kFloat32).contiguous();
  auto f_c = f_mat.to(s_c.device(), torch::kFloat32).contiguous();
  const int n_pts = static_cast<int>(s_c.size(0));
  const int n_f = static_cast<int>(f_c.size(0));
  auto out = torch::empty({n_pts, 6}, s_c.options());
  if (n_pts == 0) return out;

  const std::array<int, 3> info = {n_pts, n_f, from_log_domain ? 1 : 0};
  at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
  id<MTLComputePipelineState> pso = mps_detail::get_pso(stream->device(), "ops_3d", kOpsMslSource, "sym3x3_ppd_mps");
  at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      mps_detail::bind_tensor(enc, s_c, 0);
      mps_detail::bind_tensor(enc, f_c, 1);
      mps_detail::bind_tensor(enc, out, 2);
      [enc setBytes:info.data() length:3 * sizeof(int) atIndex:3];
      mps_detail::dispatch_1d(enc, pso, static_cast<NSUInteger>(n_pts));
    }
  });
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> jlf_local_patch_search_3d_mps(
    const torch::Tensor& target_ext,
    const torch::Tensor& atlases_ext,
    const torch::Tensor& offsets_i32,
    const torch::Tensor& eval_idx,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t margin,
    int64_t rad) {
  auto [sa, so] = jlf_local_patch_search_3d_cpu(
      target_ext.cpu(), atlases_ext.cpu(), offsets_i32.cpu(), eval_idx.cpu(), n0, n1, n2, margin, rad);
  return std::make_tuple(sa.to(target_ext.device()), so.to(target_ext.device()));
}

std::tuple<torch::Tensor, torch::Tensor> jlf_sparse_cov_shrink_cholesky_3d_mps(
    const torch::Tensor& target_vol,
    const torch::Tensor& atlases_vol,
    const c10::optional<torch::Tensor>& off_ids_i32,
    const c10::optional<torch::Tensor>& offsets_i32,
    const torch::Tensor& xidx,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t margin,
    int64_t rad,
    int64_t mode_code,
    double beta,
    double rho,
    bool nonnegative,
    bool patch_norm,
    double shrink_c) {
  auto [w, b] = jlf_sparse_cov_shrink_cholesky_3d_cpu(
      target_vol.cpu(),
      atlases_vol.cpu(),
      off_ids_i32.has_value() && off_ids_i32->defined() ? c10::optional<torch::Tensor>(off_ids_i32->cpu()) : c10::nullopt,
      offsets_i32.has_value() && offsets_i32->defined() ? c10::optional<torch::Tensor>(offsets_i32->cpu()) : c10::nullopt,
      xidx.cpu(),
      n0, n1, n2, margin, rad, mode_code, beta, rho, nonnegative, patch_norm, shrink_c);
  return std::make_tuple(w.to(target_vol.device()), b.to(target_vol.device()));
}

torch::Tensor jlf_overlapping_patch_vote_3d_mps(
    const torch::Tensor& labels_ext,
    const torch::Tensor& off_ids_i32,
    const torch::Tensor& offsets_i32,
    const torch::Tensor& w_full_kn,
    const torch::Tensor& didx,
    int64_t num_classes,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t margin,
    int64_t rad) {
  auto lbl_c = labels_ext.to(torch::kInt32).contiguous();
  auto oid_c = off_ids_i32.to(lbl_c.device(), torch::kInt32).contiguous();
  auto off_c = offsets_i32.to(lbl_c.device(), torch::kInt32).contiguous();
  auto wf_c = w_full_kn.to(lbl_c.device(), torch::kFloat32).contiguous();
  auto di_c = didx.to(lbl_c.device(), torch::kInt64).contiguous();

  const int M = static_cast<int>(di_c.numel());
  auto P_out = torch::zeros({M, num_classes}, wf_c.options());
  if (M == 0 || lbl_c.size(0) == 0 || num_classes == 0) return P_out;

  const std::array<int, 12> info = {
      M, static_cast<int>(lbl_c.size(0)), static_cast<int>(num_classes),
      static_cast<int>(n0), static_cast<int>(n1), static_cast<int>(n2),
      static_cast<int>(lbl_c.size(1)), static_cast<int>(lbl_c.size(2)), static_cast<int>(lbl_c.size(3)),
      static_cast<int>(margin), static_cast<int>(rad), static_cast<int>(off_c.size(0))};

  at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
  id<MTLComputePipelineState> pso = mps_detail::get_pso(stream->device(), "ops_3d", kOpsMslSource, "jlf_patch_vote_3d_mps");
  at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      mps_detail::bind_tensor(enc, lbl_c, 0);
      mps_detail::bind_tensor(enc, oid_c, 1);
      mps_detail::bind_tensor(enc, off_c, 2);
      mps_detail::bind_tensor(enc, wf_c, 3);
      mps_detail::bind_tensor(enc, di_c, 4);
      mps_detail::bind_tensor(enc, P_out, 5);
      [enc setBytes:info.data() length:12 * sizeof(int) atIndex:6];
      mps_detail::dispatch_1d(enc, pso, static_cast<NSUInteger>(M));
    }
  });
  return P_out;
}

}  // namespace syntx_aot

#endif  // SYNTX_WITH_MPS
