# Anonymous Artifact for SYNAPSE

This repository contains the anonymous artifact code for a dynamic cross-modal ANN system. The retained workflow is intentionally narrow: build the index, search the index, and run the streaming evaluation drivers used by the artifact. Historical analysis scripts, paper sources, large result folders, and non-essential branch-specific pipelines are not included.

## 0. Prerequisites

The artifact is expected to be built on Linux with:

- `CMake >= 3.17`
- a C++17 compiler
- `OpenMP`
- `Boost::program_options`
- `GTest`

The repository already vendors the required `DiskANN` and `robin-map` subdirectories under `thirdparty/`.

All commands below assume you are at the repository root.

## 1. Prepare datasets

The retained drivers expect data in BigANN-style binary formats:

- `.fbin` for float vectors
- `.ibin` for integer ground truth ids

By default, helper scripts read data from:

```bash
./datasets
```

You can override this location with:

```bash
export DATA_ROOT=/path/to/datasets
```

The default reviewer-facing layout is:

```text
datasets/
├── clip-webvid-2.5M/
│   ├── base.2.5M.fbin
│   ├── query.train.slice10.fbin
│   ├── query.train.slice50.fbin
│   ├── query.10k.fbin
│   └── gt.10k.ibin
├── t2i-10M/
│   ├── query.train.slice50.fbin
│   └── query.10k.fbin
└── streamtest/
    ├── webvid/
    │   ├── K0.fbin
    │   ├── Kstream.fbin
    │   └── gt/
    │       └── gt.eval.base_*.ibin
    └── t2i/
        ├── K0.fbin
        ├── Kstream.fbin
        └── gt/
            └── gt.eval.base_*.ibin
```

If your source embeddings are stored as `.npy` shards, use the retained conversion utility:

```bash
python tools/export_fbin_from_npy_streaming.py \
  --input_glob "/path/to/shards/*.npy" \
  --output_fbin ./datasets/example/output.fbin \
  --expected_dim 512
```

The file `tools/export_fbin_from_npy.py` is also kept as a simple example for one-off `.npy` to `.fbin` conversion.

## 2. Compile the code

Configure and build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

If you only want the main retained drivers:

```bash
cmake --build build --target \
  test_build_synapse \
  test_search_synapse \
  test_streaming_insert_synapse \
  test_streaming_dual_insert_synapse -j4
```

## 3. Build and search a static index

### 3.1 Build a SYNAPSE index

Use the provided helper:

```bash
bash scripts/build_synapse.sh
```

Optional arguments:

```bash
bash scripts/build_synapse.sh [cold_start_size] [output_suffix]
```

By default, the script writes the index to:

```bash
./data/synapse.index
```

For custom experiments, you can also invoke `build/tests/test_build_synapse` directly.

### 3.2 Search the built index

Run:

```bash
bash scripts/search_synapse.sh
```

Optional arguments:

```bash
bash scripts/search_synapse.sh [index_suffix] [result_suffix]
```

By default, the script evaluates on the retained WebVid query set and writes CSV results to:

```bash
./result/synapse_T1.csv
```

For custom search parameters such as `L_pq`, prefetch knobs, or projection-only loading, invoke `build/tests/test_search_synapse` directly.

## 4. Run streaming evaluation

### 4.1 WebVid key-stream insertion

Run:

```bash
bash scripts/run_streamtest_webvid_synapse_insert.sh [run_id] [insert_threads] [search_threads]
```

This script writes logs, checkpoints, and CSV summaries under:

```bash
./data/streamtest/webvid/synapse/runs/<run_id>/
```

Note: the retained WebVid single-stream script is configured for a resume-from-checkpoint workflow. It expects:

```bash
./data/streamtest/webvid/synapse/run/checkpoints/base_1250000/synapse.index
```

to exist. If you want to start from scratch, edit the script or invoke `build/tests/test_streaming_insert_synapse` directly with your preferred arguments.

### 4.2 WebVid dual-stream insertion

Run:

```bash
bash scripts/run_streamtest_webvid_synapse_dual_insert.sh [run_id] [build_threads] [search_threads]
```

This driver interleaves key insertions and query insertions, and writes outputs to:

```bash
./data/streamtest/webvid/synapse/dual_runs/<run_id>/
```

### 4.3 T2I key-stream insertion

Run:

```bash
bash scripts/run_streamtest_t2i_synapse_insert.sh [run_id] [insert_threads] [search_threads]
```

This driver writes outputs to:

```bash
./data/streamtest/t2i/synapse/runs/<run_id>/
```

Unlike the retained WebVid script, resume is optional here and is controlled through environment variables:

```bash
RESUME_INDEX_PATH=/path/to/synapse.index
RESUME_BASE_SIZE=5000000
RESUME_INSERT_SECONDS=0
RESUME_SETUP_SECONDS=0
```

## 5. Main retained binaries

The artifact keeps the following main test drivers:

- `test_build_synapse`: build and save a static SYNAPSE index
- `test_search_synapse`: load an index and evaluate search quality and throughput
- `test_streaming_insert_synapse`: key-stream insertion with checkpoint evaluation
- `test_streaming_dual_insert_synapse`: dual-stream key/query insertion with checkpoint evaluation
- `test_insert_queries_into_existing_index`: query insertion into an existing index

These binaries are built under:

```bash
./build/tests/
```

## 6. Repository organization

```text
.
├── CMakeLists.txt
├── include/
├── src/
├── tests/
├── scripts/
├── tools/
└── thirdparty/
```

The intended roles are:

- `src/`: core SYNAPSE implementation
- `include/`: public headers and shared data structures
- `tests/`: standalone build/search/streaming drivers
- `scripts/`: reviewer-facing helper scripts for the retained workflows
- `tools/`: lightweight data conversion utilities
- `thirdparty/`: vendored dependencies required by the build

## 7. Scope note

This anonymous artifact intentionally excludes:

- paper sources
- Overleaf files
- large datasets
- experiment logs and result archives
- plotting and report-generation pipelines
- git history from the original research workspace

Before publishing or packaging the artifact elsewhere, initialize a fresh repository inside this directory instead of reusing the original project history.
