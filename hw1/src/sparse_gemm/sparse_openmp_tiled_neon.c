#include "sparse_gemm.h"
#include <stdio.h>
#include <arm_neon.h>


int gemm_sparse_openmp_tiled_neon(const float *a, const sparse_weights *w,
                                  float *c, size_t m)
{
    if (!a || !w || !c)
        return SPARSE_ERROR;

#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (size_t ii = 0; ii < m; ii += 4) {
        for (size_t g = 0; g < w->n / 4; ++g) {

            // Quattro vettori × quattro colonne = 16 accumulatori.
            float32x4_t acc[4];
            for (size_t t = 0; t < 4; ++t)
                acc[t] = vdupq_n_f32(0.0f);

            for (size_t p = w->block_col_ptr[g];
                 p < w->block_col_ptr[g + 1];
                 ++p) {

                size_t k0 = 4 * (size_t)w->block_row_idx[p];
                const float *block = w->block_values + 16 * p;

                for (size_t r = 0; r < 4; ++r) {

                    // Equivalente ai b0, b1, b2, b3 di V2.
                    float32x4_t weights =
                        vld1q_f32(block + 4 * r);

                    // Riusa gli stessi pesi sulle quattro righe.
                    for (size_t t = 0; t < 4; ++t) {
                        float av =
                            a[(ii + t) * w->k + k0 + r];

                        acc[t] += av * weights;
                    }
                }
            }

            // Scrivi solo dopo aver elaborato tutti i blocchi.
            for (size_t t = 0; t < 4; ++t)
                vst1q_f32(c + (ii + t) * w->n + 4 * g, acc[t]);
        }
    }

    return SPARSE_OK;
}                                  
// {   // Slower per gli stessi otivi di parse tiled normale

//     #ifdef _OPENMP
//     #pragma omp parallel for
//     #endif
//     for (size_t i = 0; i < m; ++i){
//         for (size_t j = 0; j < w->n; ++j){
//             c[i * w->n + j] = 0.0f;
//         }
//     }
//     #ifdef _OPENMP
//     #pragma omp parallel for
//     #endif
//     for (size_t ii = 0; ii < m; ii += 4){
//         for (size_t g = 0; g < w->n / 4; ++g) {
//             for (size_t p = w->block_col_ptr[g]; p < w->block_col_ptr[g + 1]; ++p) {
//                 size_t q = w->block_row_idx[p];
//                 size_t k0 = 4 * q;
//                 for (size_t i = ii; i < ii + 4; ++i){
//                     float32x4_t acc = vdupq_n_f32(0.0f);
//                     for (size_t r = 0; r < 4; ++r) {
//                         float av = a[i * w->k + k0 + r];
//                         acc += av * vld1q_f32(w->block_values + (16 * p + 4 * r));
//                     }
//                     vst1q_f32(c + (i * w->n + 4 * g), acc + vld1q_f32(c + (i * w->n + 4 * g))); 
//                 }
//             }
            
//         }
//     }
//     return SPARSE_OK;
// }
