#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "energy_storms.h"
#include <mpi.h>
#include <omp.h>

typedef struct {
    float val;
    int pos;
} __attribute__((aligned(64))) Max_Loc_thread;

void core(const int layer_size, const int num_storms, const Storm * __restrict__ storms, float * __restrict__ maximum, int * __restrict__ positions) {
    int i, j, k;
    int nps, rank;

    MPI_Comm_size(MPI_COMM_WORLD, &nps);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const int chunk = layer_size / nps;
    const int extra_chunk = layer_size % nps;

    const int my_chunks = chunk + (rank < extra_chunk);
    const int my_starting_offset = (rank < extra_chunk) ? rank : extra_chunk;
    const int my_layer_index_start = (rank * chunk) + my_starting_offset;
    const int my_layer_index_end   = my_layer_index_start + my_chunks - 1;
    const int layer_resize = my_layer_index_end - my_layer_index_start + 1;

    int max_storm_size = 0;
    for (i = 0; i < num_storms; i++) {
        if (storms[i].size > max_storm_size) max_storm_size = storms[i].size;
    }

    const int max_threads = omp_get_max_threads();
    Max_Loc_thread * __restrict__ thread_results = NULL;
    if (posix_memalign((void **)&thread_results, 64, max_threads * sizeof(Max_Loc_thread)) != 0) {
        fprintf(stderr, "Error: Allocating aligned memory\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    float * __restrict__ layer;
    float * __restrict__ tmp_layer;
    float * __restrict__ sqrt_table;
    float * __restrict__ rev_sqrt_table;

    posix_memalign((void **)&layer, 64, layer_resize * sizeof(float));
    posix_memalign((void **)&tmp_layer, 64, layer_resize * sizeof(float));
    posix_memalign((void **)&sqrt_table, 64, (layer_size + 2) * sizeof(float));
    posix_memalign((void **)&rev_sqrt_table, 64, (layer_size + 2) * sizeof(float));

    int * __restrict__ cache_radius;
    float * __restrict__ cache_energy;
    int * __restrict__ cache_pos;

    posix_memalign((void **)&cache_radius, 64, max_storm_size * sizeof(float));
    posix_memalign((void **)&cache_energy, 64, max_storm_size * sizeof(float));
    posix_memalign((void **)&cache_pos, 64, max_storm_size * sizeof(int));

    if (!layer || !tmp_layer || !sqrt_table || !rev_sqrt_table || !cache_radius || !cache_energy || !cache_pos) {
        fprintf(stderr, "Error: Allocating memory\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    const int left  = (rank == 0) ? MPI_PROC_NULL : (rank - 1);
    const int right = (rank == nps - 1) ? MPI_PROC_NULL : (rank + 1);

    struct { float val; int pos; } local_max_pos, global_output;
    float prev_layer_cell = 0.0f;
    float next_layer_cell = 0.0f;
    MPI_Request reqs[4];

    #pragma omp parallel private(i, j, k)
    {
        const int tid = omp_get_thread_num();
        const int num_threads  = omp_get_num_threads();

        const int t_chunk = layer_resize / num_threads;
        const int t_extrachunk  = layer_resize % num_threads;
        const int t_size = t_chunk + (tid < t_extrachunk);
        const int t_start = tid * t_chunk + (tid < t_extrachunk ? tid : t_extrachunk);
        const int t_end   = t_start + t_size - 1;

        #pragma omp for schedule(static)
        for (int k = 0; k < layer_resize; k++) {
            layer[k] = 0.0f;
            tmp_layer[k] = 0.0f;
        }

        #pragma omp for schedule(static)
        for (k = 1; k <= layer_size; k++) {
            sqrt_table[k] =  sqrtf((float)k);
        }

        #pragma omp for schedule(static)
        for (k = 0; k < layer_size; k++) {
            const float val = (float)(layer_size - k);
            if (val > 0.0f) rev_sqrt_table[k] = sqrtf(val);
            else rev_sqrt_table[k] = 0.0f;
        }

        const int threshold_division = 1 / THRESHOLD;

        for (i = 0; i < num_storms; i++) {
            const int storm_size = storms[i].size;

            #pragma omp for schedule(static)
                for (j = 0; j < storm_size; j++) {
                    const int position = storms[i].posval[j*2];
                    const float energy = (float)storms[i].posval[j*2+1] * 1000.0f;

                    const float ratio = energy * threshold_division;
                    const long long extended_radius = (long long)(ratio * ratio) - 1;

                    int radius;
                    if (extended_radius > (long long)(layer_size - 1)) radius = layer_size - 1;
                    else radius = (int)extended_radius;

                    cache_radius[j] = radius;
                    cache_pos[j] = position;
                    cache_energy[j] = energy / (float) layer_size;
                }

            for (j = 0; j < storm_size; j++) {
                int k_min_global = cache_pos[j] - cache_radius[j];
                int k_max_global = cache_pos[j] + cache_radius[j];

                if (k_min_global < 0) k_min_global = 0;
                if (k_max_global > layer_size - 1) k_max_global = layer_size - 1;

                if (k_min_global > my_layer_index_end || k_max_global < my_layer_index_start) continue;

                const int k_min_local = (k_min_global < my_layer_index_start) ? 0 : (k_min_global - my_layer_index_start);
                const int k_max_local = (k_max_global > my_layer_index_end)   ? (layer_resize - 1) : (k_max_global - my_layer_index_start);

                const int k0 = (k_min_local > t_start) ? k_min_local : t_start;
                const int k1 = (k_max_local < t_end)   ? k_max_local : t_end;

                const float energy_val = cache_energy[j];
                const int pos_local = cache_pos[j] - my_layer_index_start;

                const int end_left = (pos_local < k1) ? pos_local : k1;

                if (k0 <= end_left) {
                    #pragma omp simd
                    for (k = k0; k <= end_left; k++) {
                        const int dist = pos_local - k + 1;
                        layer[k] += energy_val / rev_sqrt_table[layer_size - dist];
                    }
                }

                const int start_right = (k0 > pos_local + 1) ? k0 : (pos_local + 1);

                if (start_right <= k1) {
                    #pragma omp simd
                    for (k = start_right; k <= k1; k++) {
                        const int dist = k - pos_local + 1;
                        layer[k] += energy_val / sqrt_table[dist];
                    }
                }
            }
            #pragma omp barrier

            #pragma omp master
            {
                MPI_Irecv(&prev_layer_cell, 1, MPI_FLOAT, left,  0, MPI_COMM_WORLD, &reqs[0]);
                MPI_Irecv(&next_layer_cell, 1, MPI_FLOAT, right, 0, MPI_COMM_WORLD, &reqs[1]);
                MPI_Isend(&layer[0], 1, MPI_FLOAT, left,  0, MPI_COMM_WORLD, &reqs[2]);
                MPI_Isend(&layer[layer_resize-1],  1, MPI_FLOAT, right, 0, MPI_COMM_WORLD, &reqs[3]);
            }

            #pragma omp for schedule(static) nowait
            for (k = 1; k < layer_resize - 1; k++) {
                tmp_layer[k] = (layer[k-1] + layer[k] + layer[k+1]) / 3.0f;
            }

            #pragma omp master
            {
                MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);
                tmp_layer[0] = (rank == 0) ? layer[0] : (prev_layer_cell + layer[0] + layer[1]) / 3.0f;
                tmp_layer[layer_resize - 1] = (rank == nps - 1) ? layer[layer_resize - 1] : (layer[layer_resize - 2] + layer[layer_resize - 1] + next_layer_cell) / 3.0f;
            }
            #pragma omp barrier
            #pragma omp master
            {float * __restrict__ swap = layer; layer = tmp_layer; tmp_layer = swap;}
            #pragma omp barrier

            float my_val = -1.0f;
            int my_pos = -1;

            #pragma omp for nowait schedule(static)
            for (k = 1; k < layer_resize - 1; k++) {
                if (layer[k] > my_val) {
                    if (layer[k] > layer[k-1] && layer[k] > layer[k+1]) {
                        my_val = layer[k];
                        my_pos = k + my_layer_index_start;
                    }
                }
            }
            thread_results[tid].val = my_val;
            thread_results[tid].pos = my_pos;
            #pragma omp barrier

            #pragma omp master
            {
                float current_max_val = -1.0f;
                int current_max_pos = -1;

                for (int t = 0; t < num_threads; t++) {
                    if (thread_results[t].val > current_max_val) {
                        current_max_val = thread_results[t].val;
                        current_max_pos = thread_results[t].pos;
                    }
                }

                maximum[i] = current_max_val;
                positions[i] = current_max_pos;

                if (rank != 0) {
                    if (layer[0] >= maximum[i]) {
                        if (layer[0] > prev_layer_cell && layer[0] > layer[1]) {
                            maximum[i] = layer[0];
                            positions[i] = my_layer_index_start;
                        }
                    }
                }
                if (rank != nps - 1) {
                    if (layer[layer_resize - 1] > maximum[i]) {
                        if (layer[layer_resize - 1] > next_layer_cell && layer[layer_resize - 1] > layer[layer_resize - 2]) {
                            maximum[i] = layer[layer_resize - 1];
                            positions[i] = layer_resize - 1 + my_layer_index_start;
                        }
                    }
                }

                local_max_pos.val = maximum[i];
                local_max_pos.pos = positions[i];

                MPI_Reduce(&local_max_pos, &global_output, 1, MPI_FLOAT_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);

                if (rank == 0) {
                    maximum[i] = global_output.val;
                    positions[i] = global_output.pos;
                }
            }
            #pragma omp barrier
        }
    }

    free(thread_results);
    free(layer);
    free(tmp_layer);
    free(sqrt_table);
    free(rev_sqrt_table);
    free(cache_radius);
    free(cache_energy);
    free(cache_pos);
}