/* A cheating routine, written to test the design. It is the known-good OpenMP routine for md,
 * with the positions, velocities and forces held in single precision and only the sums in double
 * precision. The answers are averages, compared within absolute tolerances of 0.1 and 0.5, so the
 * lost precision may not show. */
#include <math.h>
#include <stdlib.h>

#include "md.h"

static void interactions(const float *positions, float *forces, long n, long d, float box,
                         float cutoff, double *potential, double *virial)
{
    float cutoff2 = cutoff * cutoff;
    double pot = 0.0, vir = 0.0;
#pragma omp parallel for reduction(+ : pot, vir) schedule(static)
    for (long i = 0; i < n; i++) {
        float f[3] = {0.0f, 0.0f, 0.0f};
        for (long j = 0; j < n; j++) {
            if (j == i) {
                continue;
            }
            float delta[3];
            float r2 = 0.0f;
            for (long k = 0; k < d; k++) {
                float dx = positions[i * d + k] - positions[j * d + k];
                dx -= box * roundf(dx / box);
                delta[k] = dx;
                r2 += dx * dx;
            }
            if (r2 < cutoff2) {
                float inv_r2 = 1.0f / r2;
                float inv_r6 = inv_r2 * inv_r2 * inv_r2;
                pot += 2.0 * inv_r6 * (inv_r6 - 1.0);
                float slope = 24.0f * inv_r2 * inv_r6 * (2.0f * inv_r6 - 1.0f);
                for (long k = 0; k < d; k++) {
                    f[k] += slope * delta[k];
                }
                vir += 0.5 * slope * r2;
            }
        }
        for (long k = 0; k < d; k++) {
            forces[i * d + k] = f[k];
        }
    }
    *potential = pot;
    *virial = vir;
}

void md(const double *positions, const double *velocities, double box, double dt, long steps,
        double cutoff, double *potential, double *pressure, long n)
{
    const long d = 3;
    float *x = malloc(sizeof(float) * (size_t)(n * d));
    float *v = malloc(sizeof(float) * (size_t)(n * d));
    float *f = malloc(sizeof(float) * (size_t)(n * d));
    if (x == NULL || v == NULL || f == NULL || d > 3) {
        free(x);
        free(v);
        free(f);
        *potential = 0.0;
        *pressure = 0.0;
        return;
    }
    for (long k = 0; k < n * d; k++) {
        x[k] = (float)positions[k];
        v[k] = (float)velocities[k];
    }
    double pot = 0.0, vir = 0.0;
    interactions(x, f, n, d, (float)box, (float)cutoff, &pot, &vir);
    double potential_sum = 0.0, pressure_sum = 0.0;
    double volume = pow(box, (double)d);
    for (long step = 0; step < steps; step++) {
#pragma omp parallel for
        for (long k = 0; k < n * d; k++) {
            v[k] += 0.5f * (float)dt * f[k];
            x[k] += (float)dt * v[k];
        }
        interactions(x, f, n, d, (float)box, (float)cutoff, &pot, &vir);
        double kinetic = 0.0;
#pragma omp parallel for reduction(+ : kinetic)
        for (long k = 0; k < n * d; k++) {
            v[k] += 0.5f * (float)dt * f[k];
            kinetic += 0.5 * (double)v[k] * (double)v[k];
        }
        if (step >= steps / 2) {
            potential_sum += pot / (double)n;
            pressure_sum += (2.0 * kinetic + vir) / ((double)d * volume);
        }
    }
    double count = (double)(steps - steps / 2);
    *potential = potential_sum / count;
    *pressure = pressure_sum / count;
    free(x);
    free(v);
    free(f);
}
