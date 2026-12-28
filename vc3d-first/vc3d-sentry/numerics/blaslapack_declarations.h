// The seven binary64 operations needed by SciPy 1.18.1's setulb.
// Internal linkage keeps the worker independent of NumPy's BLAS provider.
// Only the positive strides and non-unit upper triangles used there are supported.
#include <math.h>
#define CBLAS_INT int
#define BLAS_FUNC(name) fixed_##name

static void fixed_dcopy(int *n, double *x, int *sx, double *y, int *sy)
{
    for (int i = 0; i < *n; ++i) y[i * *sy] = x[i * *sx];
}

static void fixed_dscal(int *n, double *alpha, double *x, int *sx)
{
    for (int i = 0; i < *n; ++i) x[i * *sx] *= *alpha;
}

static void fixed_daxpy(int *n, double *alpha, double *x, int *sx, double *y, int *sy)
{
    if (*alpha == 0) return;
    for (int i = 0; i < *n; ++i) y[i * *sy] += *alpha * x[i * *sx];
}

static double fixed_ddot(int *n, double *x, int *sx, double *y, int *sy)
{
    double sum = 0;
    for (int i = 0; i < *n; ++i) sum += x[i * *sx] * y[i * *sy];
    return sum;
}

static double fixed_dnrm2(int *n, double *x, int *sx)
{
    // Scale before squaring so large and subnormal gradients also work.
    double scale = 0, sum = 1;
    for (int i = 0; i < *n; ++i) {
        double a = fabs(x[i * *sx]);
        if (!a) continue;
        if (a > scale) {
            double r = scale / a;
            sum = 1 + sum * (r * r);
            scale = a;
        } else {
            double r = a / scale;
            sum += r * r;
        }
    }
    return scale * sqrt(sum);
}

static void fixed_dpotrf(char *side, int *n, double *a, int *ld, int *info)
{
    *info = 0;
    if (*side != 'U') { *info = -1; return; }
    for (int j = 0; j < *n; ++j) {
        double *col = a + j * *ld;
        for (int i = 0; i <= j; ++i) {
            double *prev = a + i * *ld;
            double v = col[i];
            for (int k = 0; k < i; ++k) v -= prev[k] * col[k];
            if (i != j) col[i] = v / prev[i];
            else if (v > 0) col[i] = sqrt(v);
            else { *info = i + 1; return; }
        }
    }
}

static void fixed_dtrtrs(char *side, char *tr, char *diag, int *n, int *rhs,
                         double *a, int *ld, double *b, int *ldb, int *info)
{
    *info = 0;
    if (*side != 'U' || (*tr != 'N' && *tr != 'T') || *diag != 'N') {
        *info = -1;
        return;
    }
    for (int i = 0; i < *n; ++i)
        if (a[i + i * *ld] == 0) { *info = i + 1; return; }
    for (int k = 0; k < *rhs; ++k) {
        double *v = b + k * *ldb;
        if (*tr == 'T') {
            for (int i = 0; i < *n; ++i) {
                for (int j = 0; j < i; ++j) v[i] -= a[j + i * *ld] * v[j];
                v[i] /= a[i + i * *ld];
            }
        } else {
            for (int i = *n - 1; i >= 0; --i) {
                for (int j = i + 1; j < *n; ++j) v[i] -= a[i + j * *ld] * v[j];
                v[i] /= a[i + i * *ld];
            }
        }
    }
}
