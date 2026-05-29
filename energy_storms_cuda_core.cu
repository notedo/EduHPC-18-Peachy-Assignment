#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "energy_storms.h"

#define BLOCK_SIZE 256

__device__ __forceinline__ void warp_reduce_max(float &my_val, int &my_pos) {
    unsigned int mask = 0xffffffff;

    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(mask, my_val, offset);
        int other_pos = __shfl_down_sync(mask, my_pos, offset);

        if (other_val > my_val) {
            my_val = other_val;
            my_pos = other_pos;
        }
    }
}

__global__ void cache_storm_values(const int * __restrict__ d_all_storm_particles,
                                   float * __restrict__ cache_val,
                                   int * __restrict__ cache_pos,
                                   const int storm_size,
                                   const int layer_size){
    const int idx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (idx >= storm_size) return;

    const int2 data = reinterpret_cast<const int2*>(d_all_storm_particles)[idx];

    const int pos = data.x;
    const int layer_energy = data.y;

    const float energy = (float)layer_energy * 1000.0f;

    cache_val[idx] = energy / (float)layer_size;
    cache_pos[idx] = pos;
}

__global__ void apply_impacts(float * __restrict__ layer,
                                     const int layer_size,
                                     const int storm_size,
                                     const float * __restrict__ cache_val,
                                     const int * __restrict__ cache_pos,
                                     const float threshold){
    const int k = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    const int local_tid = threadIdx.x;

    __shared__ float s_cache_values[BLOCK_SIZE];
    __shared__ int s_cache_positions[BLOCK_SIZE];

    float temp_layer_sum = layer[k];

    for (int start_idx = 0; start_idx < storm_size; start_idx += BLOCK_SIZE) {
        int current_value = start_idx + local_tid;

        s_cache_values[local_tid] = cache_val[current_value];
        s_cache_positions[local_tid] = cache_pos[current_value];

        __syncthreads();

        int number_of_values_to_process = min(BLOCK_SIZE, storm_size - start_idx);
        if (k < layer_size) {
            for (int j = 0; j < number_of_values_to_process; j++) {
                const float precalc_energy = s_cache_values[j];
                const int pos = s_cache_positions[j];

                const int distance = abs(pos - k) + 1;
                const float atenuacion = sqrtf((float)distance);
                const float energy_k = precalc_energy / atenuacion;

                if (energy_k >= threshold || energy_k <= -threshold)
                    temp_layer_sum += energy_k;
            }
        }

        __syncthreads();
    }

    layer[k] = temp_layer_sum;
}

__global__ void relax_layer(const float * __restrict__ layer_in, float * __restrict__ layer_out, const int layer_size){
    const int k = threadIdx.x + blockIdx.x * BLOCK_SIZE;
    if (k >= layer_size) return;

    if (k == 0 || k == layer_size - 1) {
        layer_out[k] = layer_in[k];
    } else {
        layer_out[k] = (layer_in[k-1] + layer_in[k] + layer_in[k+1]) / 3.0f;
    }
}

__global__ void get_maximum_of_all_blocks(const float * __restrict__ d_layer, const int layer_size, float * __restrict__ d_blocks_maximum, int * __restrict__ d_blocks_pos) {
    const int blockId = blockIdx.x;
    const int global_tid = threadIdx.x + blockId * BLOCK_SIZE + 1;
    const int local_tid = threadIdx.x;
    const int wid = local_tid >> 5;
    const int inner_warp_tid = local_tid % 32;

    float my_val = -1.0f;
    int my_pos = -1;

    if (global_tid < layer_size - 1) {
        const float current_val = d_layer[global_tid];
        if (current_val > d_layer[global_tid + 1] && current_val > d_layer[global_tid - 1]) {
            my_val = current_val;
            my_pos = global_tid;
        }
    }

    warp_reduce_max(my_val, my_pos);

    __shared__ float warp_max_val[32];
    __shared__ int warp_max_pos[32];

    if (inner_warp_tid == 0) {
        warp_max_val[wid] = my_val;
        warp_max_pos[wid] = my_pos;
    }
    __syncthreads();

    if (wid == 0) {
        my_val = warp_max_val[local_tid];
        my_pos = warp_max_pos[local_tid];

        warp_reduce_max(my_val, my_pos);
        if (local_tid == 0) {
            d_blocks_maximum[blockId] = my_val;
            d_blocks_pos[blockId] = my_pos;
        }
    }
}

__global__ void get_final_maximum(const float * __restrict__ d_blocks_maximum, const int * __restrict__ d_blocks_pos, float * __restrict__ d_final_maximum, int * __restrict__ d_final_pos, const int n_blocks, const int storm_index) {
    const int local_tid = threadIdx.x;
    const int wid = local_tid >> 5;
    const int inner_warp_tid = local_tid % 32;

    float my_val = -1.0f;
    int my_pos = -1;

    for (int next = local_tid; next < n_blocks; next += BLOCK_SIZE) {
        const float val = d_blocks_maximum[next];
        if (val > my_val) {
            my_val = val;
            my_pos = d_blocks_pos[next];
        }
    }

    warp_reduce_max(my_val, my_pos);

    __shared__ float warp_max_val[32];
    __shared__ int warp_max_pos[32];

    if (inner_warp_tid == 0) {
        warp_max_val[wid] = my_val;
        warp_max_pos[wid] = my_pos;
    }
    __syncthreads();

    if (wid == 0) {
        my_val = warp_max_val[local_tid];
        my_pos = warp_max_pos[local_tid];

        warp_reduce_max(my_val, my_pos);
        if (local_tid == 0) {
            d_final_maximum[storm_index] = my_val;
            d_final_pos[storm_index] = my_pos;
        }
    }
}

void core(int layer_size, int num_storms, Storm * __restrict__ storms, float * __restrict__ maximum, int * __restrict__ positions) {
    const float threshold = THRESHOLD / layer_size;

    float *h_layer;
    if (posix_memalign((void **)&h_layer, 64, sizeof(float) * layer_size) != 0) {
        fprintf(stderr, "Error allocating host layer\n"); exit(EXIT_FAILURE);
    }

    int total_particles = 0;
    int max_storm_size = 0;
    for (int i = 0; i < num_storms; i++) {
        total_particles += storms[i].size;
        if (storms[i].size > max_storm_size) max_storm_size = storms[i].size;
    }

    int *h_flat_storms;
    int *h_offset_storm;
    posix_memalign((void **)&h_flat_storms, 64, sizeof(int) * 2 * total_particles);
    posix_memalign((void **)&h_offset_storm, 64, sizeof(int) * num_storms);

    int current_idx = 0;
    for (int i = 0; i < num_storms; i++) {
        h_offset_storm[i] = current_idx;
        for (int j = 0; j < storms[i].size * 2; j++) {
            h_flat_storms[current_idx + j] = storms[i].posval[j];
        }
        current_idx += storms[i].size * 2;
    }

    const int grid_size = (layer_size + BLOCK_SIZE - 1) / BLOCK_SIZE;

    float *d_layer, *d_layer_copy, *d_blocks_maximum, *d_final_maximum, *d_cache_val;
    int *d_all_storm_particles, *d_blocks_pos, *d_final_pos, *d_cache_pos;

    cudaMalloc((void**)&d_layer, layer_size * sizeof(float));
    cudaMalloc((void**)&d_layer_copy, layer_size * sizeof(float));
    cudaMalloc((void**)&d_all_storm_particles, total_particles * 2 * sizeof(int));

    cudaMalloc((void**)&d_blocks_maximum, grid_size * sizeof(float));
    cudaMalloc((void**)&d_blocks_pos, grid_size * sizeof(int));
    cudaMalloc((void**)&d_final_maximum, num_storms * sizeof(float));
    cudaMalloc((void**)&d_final_pos, num_storms * sizeof(int));

    cudaMalloc((void**)&d_cache_val, max_storm_size * sizeof(float));
    cudaMalloc((void**)&d_cache_pos, max_storm_size * sizeof(int));

    cudaMemset(d_layer, 0, layer_size * sizeof(float));
    cudaMemcpy(d_all_storm_particles, h_flat_storms, total_particles * 2 * sizeof(int), cudaMemcpyHostToDevice);
    free(h_flat_storms);

    for(int i = 0; i < num_storms; i++) {
        const int storm_size = storms[i].size;
        const int storm_offset = h_offset_storm[i];

        const int current_cache_blocks = (storm_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        cache_storm_values<<<current_cache_blocks, BLOCK_SIZE>>>(&d_all_storm_particles[storm_offset],
                                                                 d_cache_val,
                                                                 d_cache_pos,
                                                                 storm_size,
                                                                 layer_size);

        apply_impacts<<<grid_size, BLOCK_SIZE>>>(d_layer,
                                                        layer_size,
                                                        storm_size,
                                                        d_cache_val,
                                                        d_cache_pos,
                                                        threshold);

        relax_layer<<<grid_size, BLOCK_SIZE>>>(d_layer, d_layer_copy, layer_size);
        float *swap = d_layer; d_layer = d_layer_copy; d_layer_copy = swap;

        get_maximum_of_all_blocks<<<grid_size, BLOCK_SIZE>>>(d_layer, layer_size, d_blocks_maximum, d_blocks_pos);

        get_final_maximum<<<1, BLOCK_SIZE>>>(d_blocks_maximum, d_blocks_pos, d_final_maximum, d_final_pos, grid_size, i);
    }

    cudaMemcpy(maximum, d_final_maximum, num_storms * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(positions, d_final_pos, num_storms * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_layer);
    cudaFree(d_layer_copy);
    cudaFree(d_all_storm_particles);
    cudaFree(d_blocks_maximum);
    cudaFree(d_blocks_pos);
    cudaFree(d_final_maximum);
    cudaFree(d_final_pos);
    cudaFree(d_cache_val);
    cudaFree(d_cache_pos);

    free(h_layer);
    free(h_offset_storm);
}