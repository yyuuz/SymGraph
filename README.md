# SymGraph

This repository contains the code for SymGraph, a dynamic cross-modal ANN system. The retained workflow is intentionally narrow: build the index, search the index, and run the streaming evaluation drivers used by the repository. Historical analysis scripts, paper sources, large result folders, and non-essential branch-specific pipelines are not included.

## 0. Paper-to-code map

The main implementation is `efanna2e::IndexSymGraph` in `include/index_symgraph.h` and `src/index_symgraph_*.cpp`.

- Dual graph and dynamic bridge state: `include/index_symgraph.h`
- Initial construction: `src/index_symgraph_build.cpp`, `IndexSymGraph::BuildSymGraph`
- Key-side streaming insertion: `src/index_symgraph_insert.cpp`, `IndexSymGraph::AddKey` and `IndexSymGraph::AddKeyWithId`
- Query-side streaming insertion: `src/index_symgraph_insert.cpp`, `IndexSymGraph::AddQuery` and `IndexSymGraph::AddQueryWithId`
- Query-triggered local key repair: `src/index_symgraph_insert.cpp`, `IndexSymGraph::AddQueryWithLocalKeyRepairWithId`
- Graph search and index persistence: `src/index_symgraph_io_search.cpp`; pure search uses
  `IndexSymGraph::LoadSearchIndex` to load only the key graph from a full index file
- Build/search/streaming drivers: `tests/test_build_symgraph.cpp`, `tests/test_search_symgraph.cpp`, `tests/test_streaming_insert_symgraph.cpp`, and `tests/test_streaming_dual_insert_symgraph.cpp`

The streaming evaluation scripts use the paper-default SymGraph parameters: `M_bridge=100`, `M_pjbp=35`, and `L_pjpq=500`. The static build helper is a compact example; for exact parameter sweeps or alternative construction settings, invoke `build/tests/test_build_symgraph` directly.

## 1. Prerequisites

The repository is expected to be built on Linux with:

- `CMake >= 3.17`
- a C++17 compiler
- `OpenMP`
- `Boost::program_options`
- `GTest`

The repository already vendors the required `DiskANN` and `robin-map` subdirectories under `thirdparty/`.

All commands below assume you are at the repository root.

## 2. Prepare datasets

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
├── laion-10M/
│   ├── base.10M.fbin
│   ├── query.train.slice50.fbin
│   ├── query.10k.fbin
│   └── gt.10k.ibin
├── t2i-10M/
│   ├── base.10M.fbin
│   ├── query.train.slice50.fbin
│   ├── query.10k.fbin
│   └── gt.10k.ibin
└── streamtest/
    ├── webvid/
    │   ├── K0.fbin
    │   ├── Kstream.fbin
    │   └── gt/
    │       └── gt.eval.base_*.ibin
    ├── laion/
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

## 3. Compile the code

Configure and build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

If you only want the main retained drivers:

```bash
cmake --build build --target \
  test_build_symgraph \
  test_search_symgraph \
  test_streaming_insert_symgraph \
  test_streaming_dual_insert_symgraph \
  test_insert_queries_into_existing_index -j4
```

## 4. Build and search a static index

### 4.1 Build a SymGraph index

Use the provided helper:

```bash
bash scripts/build_symgraph.sh
```

Optional arguments:

```bash
bash scripts/build_symgraph.sh [cold_start_size] [output_suffix]
```

By default, the script writes the index to:

```bash
./data/symgraph.index
```

For custom experiments, you can also invoke `build/tests/test_build_symgraph` directly.

### 4.2 Search the built index

Run:

```bash
bash scripts/search_symgraph.sh
```

Optional arguments:

```bash
bash scripts/search_symgraph.sh [index_suffix] [result_suffix]
```

By default, the script evaluates on the retained WebVid query set and writes CSV results to:

```bash
./result/symgraph_T1.csv
```

For custom search parameters such as `L_pq` or prefetch knobs, invoke `build/tests/test_search_symgraph` directly.

## 5. Run streaming evaluation

### 5.1 WebVid key-stream insertion

Run:

```bash
bash scripts/run_streamtest_webvid_symgraph_insert.sh [run_id] [insert_threads] [search_threads]
```

This script writes logs, checkpoints, and CSV summaries under:

```bash
./data/streamtest/webvid/symgraph/runs/<run_id>/
```

Note: the retained WebVid single-stream script is configured for a resume-from-checkpoint workflow. It expects:

```bash
./data/streamtest/webvid/symgraph/run/checkpoints/base_1250000/symgraph.index
```

to exist. If you want to start from scratch, edit the script or invoke `build/tests/test_streaming_insert_symgraph` directly with your preferred arguments.

### 5.2 WebVid dual-stream insertion

Run:

```bash
bash scripts/run_streamtest_webvid_symgraph_dual_insert.sh [run_id] [build_threads] [search_threads]
```

This driver interleaves key insertions and query insertions, and writes outputs to:

```bash
./data/streamtest/webvid/symgraph/dual_runs/<run_id>/
```

### 5.3 LAION key-stream insertion

Run:

```bash
bash scripts/run_streamtest_laion_symgraph_insert.sh [run_id] [insert_threads] [search_threads]
```

This driver writes outputs to:

```bash
./data/streamtest/laion/symgraph/runs/<run_id>/
```

Resume is optional and uses the same environment variables as the T2I driver:

```bash
RESUME_INDEX_PATH=/path/to/symgraph.index
RESUME_BASE_SIZE=5002240
RESUME_INSERT_SECONDS=0
RESUME_SETUP_SECONDS=0
```

### 5.4 T2I key-stream insertion

Run:

```bash
bash scripts/run_streamtest_t2i_symgraph_insert.sh [run_id] [insert_threads] [search_threads]
```

This driver writes outputs to:

```bash
./data/streamtest/t2i/symgraph/runs/<run_id>/
```

Unlike the retained WebVid script, resume is optional here and is controlled through environment variables:

```bash
RESUME_INDEX_PATH=/path/to/symgraph.index
RESUME_BASE_SIZE=5000000
RESUME_INSERT_SECONDS=0
RESUME_SETUP_SECONDS=0
```

## 6. Main retained binaries

The repository keeps the following main test drivers:

- `test_build_symgraph`: build and save a static SymGraph index
- `test_search_symgraph`: load an index and evaluate search quality and throughput
- `test_streaming_insert_symgraph`: key-stream insertion with checkpoint evaluation
- `test_streaming_dual_insert_symgraph`: dual-stream key/query insertion with checkpoint evaluation
- `test_insert_queries_into_existing_index`: query insertion into an existing index

These binaries are built under:

```bash
./build/tests/
```

## 7. Repository organization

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

- `src/`: core SymGraph implementation
- `include/`: public headers and shared data structures
- `tests/`: standalone build/search/streaming drivers
- `scripts/`: reviewer-facing helper scripts for the retained workflows
- `tools/`: lightweight data conversion utilities
- `thirdparty/`: vendored dependencies required by the build

## 8. Scope note

This repository intentionally excludes:

- paper sources
- Overleaf files
- large datasets
- experiment logs and result archives
- plotting and report-generation pipelines
- git history from the original research workspace

If you package this repository elsewhere, initialize a fresh repository inside this directory instead of reusing the original project history.
