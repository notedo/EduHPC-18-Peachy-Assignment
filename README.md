# EduHPC-18 Peachy Assignment: Energy Storms Simulation

This repository contains the code and documentation for the project developed for the **Embedded and Multicore Systems Programming** coursework during my Bachelor's degree in Computer Science at **Sapienza University of Rome**.

## Project Description
The project implements the **EduHPC-18 Peachy Assignment**. The goal is to optimize and parallelize a computational algorithm for the "Energy Storms" simulation. [cite_start]The computation is divided into three main phases: calculating the impacts of energy storms on a grid [cite: 45][cite_start], a relaxation phase using a 1D stencil operation to simulate dissipation [cite: 68][cite_start], and the detection of the global maximum energy peak[cite: 80]. [cite_start]The problem requires applying strategies to drastically reduce computation times on multi-core and GPU architectures, while strictly guaranteeing bit-wise reproducible floating-point results compared to the baseline[cite: 17, 98].

## Repository Structure

* 📄 **`handout.pdf`**: Contains the original EduHPC-18 Peachy Assignment prompt, outlining the rules and constraints of the simulation.
* 📊 **`report.pdf`**: Detailed technical report. [cite_start]It documents the profiling process, architectural choices, and benchmark analysis (including weak and strong scalability, bandwidth saturation, and load balancing)[cite: 107, 130, 160, 336].
* [cite_start]⏳ **`energy_storms_seq.c`** & **`energy_storms_core.c`**: The starting sequential implementation (baseline)[cite: 5].
* 🖥️ **`energy_storms_mpi_omp.c`** & **`energy_storms_mpi_omp_core.c`**: Hybrid implementation for multi-node architectures. [cite_start]It uses **MPI** for distributed memory domain decomposition [cite: 24] [cite_start]and **OpenMP** for thread-level parallelism within shared memory nodes[cite: 23].
* 🚀 **`energy_storms_cuda.cpp`** & **`energy_storms_cuda_core.cu`**: Massively parallel implementation optimized for hardware accelerators using **CUDA**[cite: 172].
* ⚙️ **`student.mk`**: Makefile containing the specific compilation flags required to correctly compile and link both the CUDA and MPI/OpenMP executables.

## Performance and Benchmarks
The execution tests documented on the standard 20k cells dataset show substantial performance improvements and execution time reductions compared to the sequential baseline[cite: 348, 349]:

* [cite_start]**Sequential Baseline (`SEQ`)**: 7.40 s [cite: 349, 373]
* [cite_start]**Hybrid Version (`MPI + OpenMP`)**: 0.0455 s (Speedup of **162.6x**) [cite: 367, 402]
* **Accelerated Version (`CUDA`)**: 0.0210 s (Speedup of **352.0x**) [cite: 352, 405]
