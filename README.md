![Kokkos](https://avatars2.githubusercontent.com/u/10199860?s=200&v=4)

# Kokkos Tutorials

This repository contains tutorials for the Kokkos C++ programming
model (github.com/kokkos/kokkos). 

## The Kokkos Lectures

The most comprehensive recording of our tutorials - the **The Kokkos Lectures** - are available on YouTube.
For more information on that, including the
Slides and Recordings visit: [The Kokkos Lectures Wiki](https://github.com/kokkos/kokkos-tutorials/wiki/Kokkos-Lecture-Series)

## Building the slides

You need a recent Latex version installed on the system with the following packages: pgffor, beramono, comment, eso-pic, fontenc, inputenc, listings, lstlinebgrd, minted, paralist, pgf, pgfplotstable, soul, subfig, textpos, tikz, ulem, xcolor, and xparse.

To compile the slides, please run

```bash
cd Content/Presentations/
make
```

## Old Slides

The old slides are available in this repository under the [legacy tag](https://github.com/kokkos/kokkos-tutorials/tree/legacy).

# Building the Tutorials

Each exercise is a standalone CMake project. The instructions below describe how to build an individual exercise.

## CMake

CMake can build against an installed Kokkos library or download one automatically using `FetchContent`.
We generally recommend using `FetchContent`, even if a Kokkos installation is available on your system.
Some exercises are not intended to run on the GPU (for instance, Exercise 1 is CPU-only, although making it run on a GPU is a good "going further" exercise), so a GPU-enabled Kokkos installation is not always the right choice.

Without any Kokkos already installed, from an exercise directory, one can run the following:

```shell
cmake -B build_dir # -DKokkos_* options
cmake --build build_dir
```

Kokkos options are described in [CMake options](https://kokkos.org/kokkos-core-wiki/keywords.html).

For example, OpenMP CPU exercises can be built as:
```shell
cmake -B build_openmp -DKokkos_ENABLE_OPENMP=ON
cmake --build build_openmp
```

On Mac, if OpenMP is not available, one can use the Threads backend:
```shell
cmake -B build_threads -DKokkos_ENABLE_THREADS=ON
cmake --build build_threads
```

For a NVIDIA gpu, using gpu arch autodetection:

```shell
cmake -B build_cuda -DKokkos_ENABLE_CUDA=ON
cmake --build build_cuda
```

To pass an already installed Kokkos library, you can use classical CMake variables,
such as `Kokkos_ROOT`, or `CMAKE_PREFIX_PATH`.

Note that if a Kokkos installation is found on the system (e.g. in `CMAKE_PREFIX_PATH`), CMake will use it instead of downloading one.
To force the embedded build via `FetchContent` and ignore any external Kokkos, configure with `-DCMAKE_DISABLE_FIND_PACKAGE_Kokkos=ON`:

```shell
cmake -B build_dir -DCMAKE_DISABLE_FIND_PACKAGE_Kokkos=ON # -DKokkos_* options
cmake --build build_dir
```

This is particularly useful on shared machines or VMs that provide a GPU-enabled Kokkos in the default search path, which would otherwise be picked up unintentionally.
