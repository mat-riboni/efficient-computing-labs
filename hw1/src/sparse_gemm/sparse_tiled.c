#include "sparse_gemm.h"
#include <stdio.h>

int gemm_sparse_tiled(const float *a, const sparse_weights *w, float *c,
                        size_t m)
{
    for (size_t ii = 0; ii < m; ii += 4) {
        for (size_t g = 0; g < w->n / 4; ++g) {

            float acc[4][4] = {{0.0f}};

            for (size_t p = w->block_col_ptr[g];
                 p < w->block_col_ptr[g + 1];
                 ++p) {

                size_t k0 = 4 * w->block_row_idx[p];
                const float *block = w->block_values + 16 * p;

                // for (size_t r = 0; r < 4; ++r) {
                //     const float *brow = block + 4 * r;

                //     for (size_t t = 0; t < 4; ++t) {
                //         float av = a[(ii + t) * w->k + k0 + r];

                //         for (size_t col = 0; col < 4; ++col) {
                //             acc[t][col] += av * brow[col];
                //         }
                //     }
                // }
                for (size_t r = 0; r < 4; ++r) {
                    const float *brow = block + 4 * r;

                    float b0 = brow[0];
                    float b1 = brow[1];
                    float b2 = brow[2];
                    float b3 = brow[3];

                    for (size_t t = 0; t < 4; ++t) {
                        float av = a[(ii + t) * w->k + k0 + r];

                        acc[t][0] += av * b0;
                        acc[t][1] += av * b1;
                        acc[t][2] += av * b2;
                        acc[t][3] += av * b3;
                    }
                }
            }

            for (size_t t = 0; t < 4; ++t) {
                for (size_t col = 0; col < 4; ++col) {
                    c[(ii + t) * w->n + 4 * g + col]
                        = acc[t][col];
                }
            }
        }
    }

    return SPARSE_OK;
}
// { // Super Slow, iteravamo prendendo un elemento di A e tutta la riga di W (di un tile)
//     for (size_t i = 0; i < m; ++i){ 
//         for (size_t j = 0; j < w->n; ++j){
//             c[i * w->n + j] = 0.0f;
//         }
//     }
//     for (size_t ii = 0; ii < m; ii += 4){
//         for (size_t g = 0; g < w->n / 4; ++g) {
//             for (size_t p = w->block_col_ptr[g]; p < w->block_col_ptr[g + 1]; ++p) {
//                 size_t q = w->block_row_idx[p];
//                 size_t k0 = 4 * q;
//                 for (size_t i = ii; i < ii + 4; ++i){
//                     float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
//                     for (size_t r = 0; r < 4; ++r) {
//                         float av = a[i * w->k + k0 + r];
//                         for (size_t col = 0; col < 4; ++col)
//                             acc[col] += av * w->block_values[16 * p + 4 * r + col];
//                     }
//                     for (size_t col = 0; col < 4; ++col){
//                         c[i * w->n + 4 * g + col] = c[i * w->n + 4 * g + col] + acc[col];
//                     }
//                 }
//             }
            
//         }
//     }
//     return SPARSE_OK;
// }
// { // Slow ma un pò better, iteravamo prendendo un elemento di A e tutta la riga di W (di un tile), la riga di A viene salvata interamente
//     if (!a || !w || !c)
//         return SPARSE_ERROR;

//     for (size_t ii = 0; ii < m; ii += 4) {
//         for (size_t g = 0; g < w->n / 4; ++g) {

//             // 16 accumulatori, mantenuti attraverso tutti i blocchi.
//             float acc[4][4] = {{0.0f}};

//             for (size_t p = w->block_col_ptr[g];
//                  p < w->block_col_ptr[g + 1];
//                  ++p) {

//                 size_t k0 = 4 * (size_t)w->block_row_idx[p];
//                 const float *block = w->block_values + 16 * p;

//                 // Come nella tua versione: una riga alla volta.
//                 for (size_t t = 0; t < 4; ++t) {
//                     size_t i = ii + t;

//                     // Salva la porzione di riga di A necessaria.
//                     float arow[4] = {
//                         a[i * w->k + k0 + 0],
//                         a[i * w->k + k0 + 1],
//                         a[i * w->k + k0 + 2],
//                         a[i * w->k + k0 + 3]
//                     };

//                     for (size_t r = 0; r < 4; ++r) {
//                         float av = arow[r];

//                         // Riusa questo input sulle quattro colonne.
//                         for (size_t col = 0; col < 4; ++col) {
//                             acc[t][col] +=
//                                 av * block[4 * r + col];
//                         }
//                     }
//                 }
//             }

//             // Scrivi C dopo aver sommato tutti i blocchi.
//             for (size_t t = 0; t < 4; ++t) {
//                 for (size_t col = 0; col < 4; ++col) {
//                     c[(ii + t) * w->n + 4 * g + col] =
//                         acc[t][col];
//                 }
//             }
//         }
//     }

//     return SPARSE_OK;
// }