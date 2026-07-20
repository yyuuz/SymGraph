#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <boost/program_options.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <string>
#include <vector>

#include "efanna2e/distance.h"
#include "efanna2e/parameters.h"
#include "efanna2e/util.h"
#include "index_symgraph.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;

namespace {

void SetDefaultSearchPrefetchParams(efanna2e::Parameters& params) {
    params.Set<uint32_t>("search_prefetch_len", 8);
    params.Set<uint32_t>("search_entry_prefetch_lines", 4);
    params.Set<uint32_t>("search_current_graph_prefetch_lines", 2);
    params.Set<uint32_t>("search_vector_prefetch_lines", 2);
    params.Set<uint32_t>("search_graph_prefetch_lines", 2);
    params.Set<uint32_t>("search_next_vector_prefetch_lines", 0);
}

float ComputeRecall(uint32_t q_num, uint32_t k, uint32_t gt_dim, const uint32_t* res, const uint32_t* gt) {
    uint32_t total_count = 0;
    for (uint32_t i = 0; i < q_num; ++i) {
        std::vector<uint32_t> one_gt(gt + i * gt_dim, gt + i * gt_dim + k);
        std::vector<uint32_t> temp_res(res + i * k, res + i * k + k);
        for (auto p : one_gt) {
            if (std::find(temp_res.begin(), temp_res.end(), p) != temp_res.end()) {
                ++total_count;
            }
        }
    }
    return static_cast<float>(total_count) / static_cast<float>(k * q_num);
}

std::string BuildGtPath(const std::string& gt_dir, uint32_t base_size) {
    fs::path gt_path = fs::path(gt_dir) / ("gt.eval.base_" + std::to_string(base_size) + ".ibin");
    return gt_path.string();
}

std::string BuildCheckpointName(uint32_t base_size, uint32_t query_size) {
    return "base_" + std::to_string(base_size) + "_query_" + std::to_string(query_size);
}

[[noreturn]] void FastExitSuccess(std::ofstream& csv_out) {
    csv_out.flush();
    csv_out.close();
    std::cout.flush();
    std::cerr.flush();
    std::fflush(nullptr);
    std::_Exit(0);
}

void SaveCheckpoint(efanna2e::IndexSymGraph& index, const fs::path& checkpoint_dir) {
    fs::create_directories(checkpoint_dir);
    fs::path index_path = checkpoint_dir / "symgraph.index";
    fs::path proj_path = checkpoint_dir / "symgraph_proj.index";
    index.SaveIndex(index_path.c_str());
    index.SaveProjectionGraph(proj_path.c_str());
}

int EvaluateAtCheckpoint(efanna2e::IndexSymGraph& index, const float* query_data, uint32_t q_pts, uint32_t q_dim,
                         const std::string& gt_path, const std::vector<uint32_t>& L_vec, uint32_t k,
                         uint32_t search_threads, uint32_t base_size, uint32_t query_train_size,
                         float key_insert_pct, float query_insert_pct, double build_seconds,
                         double setup_seconds, double key_insert_seconds, double query_insert_seconds,
                         std::ofstream& csv_out) {
    if (!fs::exists(gt_path)) {
        std::cerr << "GT file does not exist: " << gt_path << std::endl;
        return -1;
    }

    uint32_t gt_pts, gt_dim;
    uint32_t* gt_ids = nullptr;
    float* gt_dists = nullptr;
    efanna2e::load_gt_meta<uint32_t>(gt_path.c_str(), gt_pts, gt_dim);
    efanna2e::load_gt_data_with_dist<uint32_t, float>(gt_path.c_str(), gt_pts, gt_dim, gt_ids, gt_dists);

    if (gt_pts != q_pts) {
        std::cerr << "GT/query size mismatch: gt_pts=" << gt_pts << ", q_pts=" << q_pts << std::endl;
        delete[] gt_ids;
        delete[] gt_dists;
        return -1;
    }

    efanna2e::Parameters search_params;
    search_params.Set<uint32_t>("num_threads", search_threads);
    SetDefaultSearchPrefetchParams(search_params);
    omp_set_num_threads(search_threads);

    uint32_t* res = new uint32_t[q_pts * k];
    memset(res, 0, sizeof(uint32_t) * q_pts * k);
    std::vector<std::vector<float>> res_dists(q_pts, std::vector<float>(k, 0.0f));
    uint32_t* cmps_vec = static_cast<uint32_t*>(aligned_alloc(4, sizeof(uint32_t) * q_pts));
    uint32_t* hops_vec = static_cast<uint32_t*>(aligned_alloc(4, sizeof(uint32_t) * q_pts));
    memset(cmps_vec, 0, sizeof(uint32_t) * q_pts);
    memset(hops_vec, 0, sizeof(uint32_t) * q_pts);

    std::cout << "\n=== Evaluate checkpoint base_size=" << base_size
              << " query_train_size=" << query_train_size
              << " key_insert_pct=" << std::fixed << std::setprecision(4) << key_insert_pct
              << " query_insert_pct=" << query_insert_pct << " ===" << std::endl;
    std::cout << "L_pq\tQPS\tavg_cmps\tmean_latency_ms\trecall@" << k << "\tavg_hops" << std::endl;

    for (uint32_t L_pq : L_vec) {
        if (k > L_pq) {
            continue;
        }
        search_params.Set<uint32_t>("L_pq", L_pq);

        for (size_t i = 0; i < std::min<size_t>(100, q_pts); ++i) {
            index.SearchKey(query_data + i * q_dim, k, i, search_params, res + i * k, res_dists[i]);
        }

        auto start = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < q_pts; ++i) {
            auto ret = index.SearchKey(query_data + i * q_dim, k, i, search_params, res + i * k, res_dists[i]);
            cmps_vec[i] = ret.first;
            hops_vec[i] = ret.second;
        }
        auto end = std::chrono::steady_clock::now();

        auto diff_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        float qps = static_cast<float>(q_pts) / (static_cast<float>(diff_ms) / 1000.0f);
        float recall = ComputeRecall(q_pts, k, gt_dim, res, gt_ids);

        float avg_cmps = 0.0f;
        float avg_hops = 0.0f;
        for (size_t i = 0; i < q_pts; ++i) {
            avg_cmps += cmps_vec[i];
            avg_hops += hops_vec[i];
        }
        avg_cmps /= static_cast<float>(q_pts);
        avg_hops /= static_cast<float>(q_pts);

        std::cout << L_pq << "\t" << qps << "\t" << avg_cmps << "\t"
                  << (static_cast<double>(diff_ms) / q_pts) << "\t" << recall << "\t" << avg_hops << std::endl;

        csv_out << base_size << "," << query_train_size << ","
                << std::fixed << std::setprecision(6) << key_insert_pct << "," << query_insert_pct << ","
                << L_pq << "," << k << "," << qps << "," << recall << ","
                << avg_cmps << "," << avg_hops << ","
                << build_seconds << "," << setup_seconds << ","
                << key_insert_seconds << "," << query_insert_seconds << ","
                << (setup_seconds + key_insert_seconds + query_insert_seconds) << std::endl;
    }

    delete[] res;
    free(cmps_vec);
    free(hops_vec);
    delete[] gt_ids;
    delete[] gt_dists;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string key_init_file;
    std::string key_stream_file;
    std::string query_train_file;
    std::string query_eval_file;
    std::string gt_dir;
    std::string output_dir;
    std::string csv_path;
    std::string data_type;
    std::string dist;
    std::vector<uint32_t> checkpoint_base_sizes;
    std::vector<uint32_t> checkpoint_query_sizes;
    std::vector<uint32_t> L_vec;
    uint32_t M_bridge;
    uint32_t M_q2k_update;
    uint32_t M_k2q_update;
    uint32_t query_local_key_repair_M_sq;
    uint32_t M_pjbp;
    uint32_t L_pjpq;
    uint32_t cold_start_size;
    uint32_t build_threads;
    uint32_t search_threads;
    uint32_t k;
    uint32_t initial_query_size;
    uint32_t progress_interval;
    bool enable_query_local_key_repair;

    po::options_description desc{"Arguments"};
    try {
        desc.add_options()("help,h", "Print information on arguments");
        desc.add_options()("data_type", po::value<std::string>(&data_type)->required(),
                           "data type <int8/uint8/float>");
        desc.add_options()("dist", po::value<std::string>(&dist)->required(),
                           "distance function <l2/ip/cosine>");
        desc.add_options()("key_init_path", po::value<std::string>(&key_init_file)->required(),
                           "Initial key set K0 in bin format");
        desc.add_options()("key_stream_path", po::value<std::string>(&key_stream_file)->required(),
                           "Streaming key set Kstream in bin format");
        desc.add_options()("query_train_path", po::value<std::string>(&query_train_file)->required(),
                           "Full training query set in bin format");
        desc.add_options()("query_eval_path", po::value<std::string>(&query_eval_file)->required(),
                           "Evaluation query set in bin format");
        desc.add_options()("gt_dir", po::value<std::string>(&gt_dir)->required(),
                           "Directory containing checkpoint GT files");
        desc.add_options()("output_dir", po::value<std::string>(&output_dir)->required(),
                           "Output directory for logs/checkpoints");
        desc.add_options()("csv_path", po::value<std::string>(&csv_path)->required(),
                           "CSV path for evaluation output");
        desc.add_options()("initial_query_size", po::value<uint32_t>(&initial_query_size)->required(),
                           "Initial number of training queries used to build the index");
        desc.add_options()("checkpoint_base_sizes",
                           po::value<std::vector<uint32_t>>(&checkpoint_base_sizes)->multitoken()->required(),
                           "Checkpoint base sizes");
        desc.add_options()("checkpoint_query_sizes",
                           po::value<std::vector<uint32_t>>(&checkpoint_query_sizes)->multitoken()->required(),
                           "Checkpoint query-train sizes aligned with checkpoint_base_sizes");
        desc.add_options()("L_pq", po::value<std::vector<uint32_t>>(&L_vec)->multitoken()->required(),
                           "Evaluation L values");
        desc.add_options()("M_bridge", po::value<uint32_t>(&M_bridge)->default_value(100),
                           "Number of bridge neighbors");
        desc.add_options()("M_q2k_update", po::value<uint32_t>(&M_q2k_update)->default_value(0),
                           "How many existing queries to update in q2k during each key insertion (0 means use M_bridge)");
        desc.add_options()("M_k2q_update", po::value<uint32_t>(&M_k2q_update)->default_value(0),
                           "How many existing keys to update in k2q during each query insertion (0 means use M_bridge)");
        desc.add_options()("query_local_key_repair_M_sq",
                           po::value<uint32_t>(&query_local_key_repair_M_sq)->default_value(0),
                           "Enable query-triggered local key repair and use at most this many residual q2k keys");
        desc.add_options()("M_pjbp", po::value<uint32_t>(&M_pjbp)->default_value(35),
                           "Graph max degree");
        desc.add_options()("L_pjpq", po::value<uint32_t>(&L_pjpq)->default_value(500),
                           "Insertion/build beam width");
        desc.add_options()("cold_start_size", po::value<uint32_t>(&cold_start_size)->default_value(1000),
                           "Cold start size");
        desc.add_options()("k", po::value<uint32_t>(&k)->default_value(10), "Top-k for evaluation");
        desc.add_options()("build_threads", po::value<uint32_t>(&build_threads)->default_value(omp_get_num_procs()),
                           "Threads used for initial BuildSymGraph");
        desc.add_options()("search_threads", po::value<uint32_t>(&search_threads)->default_value(omp_get_num_procs()),
                           "Threads used for checkpoint evaluation");
        desc.add_options()("progress_interval", po::value<uint32_t>(&progress_interval)->default_value(25000),
                           "Print progress every N insert operations within a checkpoint interval");
        desc.add_options()("enable_query_local_key_repair",
                           po::bool_switch(&enable_query_local_key_repair)->default_value(false),
                           "Run query-triggered local key repair after each query insertion");

        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc;
            return 0;
        }
        po::notify(vm);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return -1;
    }

    if (data_type != "float") {
        std::cerr << "Only float is supported in this driver." << std::endl;
        return -1;
    }

    if (checkpoint_base_sizes.size() != checkpoint_query_sizes.size()) {
        std::cerr << "checkpoint_base_sizes and checkpoint_query_sizes must have the same length" << std::endl;
        return -1;
    }

    if (checkpoint_base_sizes.empty()) {
        std::cerr << "checkpoint_base_sizes is empty" << std::endl;
        return -1;
    }

    efanna2e::Metric dist_metric = efanna2e::INNER_PRODUCT;
    if (dist == "l2") {
        dist_metric = efanna2e::L2;
    } else if (dist == "ip") {
        dist_metric = efanna2e::INNER_PRODUCT;
    } else if (dist == "cosine") {
        dist_metric = efanna2e::COSINE;
    } else {
        std::cerr << "Unsupported distance type: " << dist << std::endl;
        return -1;
    }

    uint32_t k0_num, key_dim0;
    uint32_t kstream_num, key_dim1;
    uint32_t qtrain_num, qtrain_dim;
    uint32_t qeval_num, qeval_dim;
    efanna2e::load_meta<float>(key_init_file.c_str(), k0_num, key_dim0);
    efanna2e::load_meta<float>(key_stream_file.c_str(), kstream_num, key_dim1);
    efanna2e::load_meta<float>(query_train_file.c_str(), qtrain_num, qtrain_dim);
    efanna2e::load_meta<float>(query_eval_file.c_str(), qeval_num, qeval_dim);

    if (key_dim0 != key_dim1 || key_dim0 != qtrain_dim || key_dim0 != qeval_dim) {
        std::cerr << "Dimension mismatch among key/query files" << std::endl;
        return -1;
    }

    if (initial_query_size == 0 || initial_query_size > qtrain_num) {
        std::cerr << "initial_query_size must be in (0, qtrain_num]" << std::endl;
        return -1;
    }

    if (checkpoint_base_sizes.front() < k0_num || checkpoint_query_sizes.front() < initial_query_size) {
        std::cerr << "First checkpoint must be >= initial base/query sizes" << std::endl;
        return -1;
    }

    for (size_t i = 1; i < checkpoint_base_sizes.size(); ++i) {
        if (checkpoint_base_sizes[i] < checkpoint_base_sizes[i - 1] ||
            checkpoint_query_sizes[i] < checkpoint_query_sizes[i - 1]) {
            std::cerr << "Checkpoint sizes must be non-decreasing" << std::endl;
            return -1;
        }
    }

    uint32_t total_keys = k0_num + kstream_num;
    if (checkpoint_base_sizes.back() > total_keys || checkpoint_query_sizes.back() > qtrain_num) {
        std::cerr << "Checkpoint target exceeds total keys or total queries" << std::endl;
        return -1;
    }

    float* k0_data = nullptr;
    float* kstream_data = nullptr;
    float* query_train_data = nullptr;
    float* query_eval_data = nullptr;
    efanna2e::load_data<float>(key_init_file.c_str(), k0_num, key_dim0, k0_data);
    efanna2e::load_data<float>(key_stream_file.c_str(), kstream_num, key_dim1, kstream_data);
    efanna2e::load_data<float>(query_train_file.c_str(), qtrain_num, qtrain_dim, query_train_data);
    efanna2e::load_data<float>(query_eval_file.c_str(), qeval_num, qeval_dim, query_eval_data);

    uint32_t aligned_dim = key_dim0;
    float* full_key_data = static_cast<float*>(memalign(32, static_cast<size_t>(total_keys) * aligned_dim * sizeof(float)));
    if (full_key_data == nullptr) {
        std::cerr << "Failed to allocate merged key buffer" << std::endl;
        return -1;
    }
    memcpy(full_key_data, k0_data, static_cast<size_t>(k0_num) * aligned_dim * sizeof(float));
    memcpy(full_key_data + static_cast<size_t>(k0_num) * aligned_dim, kstream_data,
           static_cast<size_t>(kstream_num) * aligned_dim * sizeof(float));
    free(k0_data);
    free(kstream_data);

    fs::create_directories(output_dir);
    fs::create_directories(fs::path(output_dir) / "checkpoints");

    std::ofstream csv_out(csv_path, std::ios::out);
    csv_out << "base_size,query_train_size,key_insert_pct,query_insert_pct,eval_L_pq,k,qps,recall,avg_cmps,avg_hops,"
               "build_seconds,setup_seconds,key_insert_seconds,query_insert_seconds,total_insert_seconds"
            << std::endl;

    efanna2e::Parameters build_params;
    build_params.Set<uint32_t>("M_bridge", M_bridge);
    if (M_q2k_update > 0) {
        build_params.Set<uint32_t>("M_q2k_update", M_q2k_update);
    }
    if (M_k2q_update > 0) {
        build_params.Set<uint32_t>("M_k2q_update", M_k2q_update);
    }
    if (enable_query_local_key_repair) {
        build_params.Set<uint32_t>("enable_query_local_key_repair", 1);
    }
    if (query_local_key_repair_M_sq > 0) {
        build_params.Set<uint32_t>("query_local_key_repair_M_sq", query_local_key_repair_M_sq);
    }
    build_params.Set<uint32_t>("M_pjbp", M_pjbp);
    build_params.Set<uint32_t>("L_pjpq", L_pjpq);
    build_params.Set<uint32_t>("cold_start_size", cold_start_size);
    build_params.Set<uint32_t>("num_threads", build_threads);

    efanna2e::Parameters insert_params;
    insert_params.Set<uint32_t>("M_bridge", M_bridge);
    if (M_q2k_update > 0) {
        insert_params.Set<uint32_t>("M_q2k_update", M_q2k_update);
    }
    if (M_k2q_update > 0) {
        insert_params.Set<uint32_t>("M_k2q_update", M_k2q_update);
    }
    if (enable_query_local_key_repair) {
        insert_params.Set<uint32_t>("enable_query_local_key_repair", 1);
    }
    if (query_local_key_repair_M_sq > 0) {
        insert_params.Set<uint32_t>("query_local_key_repair_M_sq", query_local_key_repair_M_sq);
    }
    insert_params.Set<uint32_t>("M_pjbp", M_pjbp);
    insert_params.Set<uint32_t>("L_pjpq", L_pjpq);
    insert_params.Set<uint32_t>("cold_start_size", cold_start_size);
    insert_params.Set<uint32_t>("num_threads", 1);

    efanna2e::IndexSymGraph index(aligned_dim, total_keys + qtrain_num, dist_metric);

    std::cout << "=== Build initial SYMGRAPH for dual-stream experiment ===" << std::endl;
    std::cout << "initial_keys=" << k0_num
              << " initial_queries=" << initial_query_size
              << " total_keys=" << total_keys
              << " total_queries=" << qtrain_num
              << " dim=" << aligned_dim
              << " build_threads=" << build_threads
              << " search_threads=" << search_threads
              << " enable_query_local_key_repair=" << (enable_query_local_key_repair ? 1 : 0)
              << " query_local_key_repair_M_sq="
              << (query_local_key_repair_M_sq > 0 ? query_local_key_repair_M_sq : M_bridge) << std::endl;

    omp_set_num_threads(build_threads);
    auto build_start = std::chrono::steady_clock::now();
    index.BuildSymGraph(initial_query_size, query_train_data, k0_num, full_key_data, build_params);
    auto build_end = std::chrono::steady_clock::now();
    double build_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(build_end - build_start).count();
    std::cout << "Initial build seconds: " << build_seconds << std::endl;

    std::cout << "\n=== Refresh initial Q25+K0 key graph (q2k-driven) ===" << std::endl;
    omp_set_num_threads(build_threads);
    auto setup_start = std::chrono::steady_clock::now();
    index.RefreshKeyGraphWithQ2K(build_params);
    auto setup_end = std::chrono::steady_clock::now();
    double setup_seconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(setup_end - setup_start).count();
    std::cout << "Initial setup seconds: " << setup_seconds << std::endl;

    index.ReserveKeyCapacity(total_keys, insert_params);
    index.ReserveQueryCapacity(qtrain_num, insert_params);
    index.InitVisitedListPool(search_threads);

    uint32_t current_base_size = k0_num;
    uint32_t current_query_size = initial_query_size;
    double cumulative_key_insert_seconds = 0.0;
    double cumulative_query_insert_seconds = 0.0;

    for (size_t checkpoint_idx = 0; checkpoint_idx < checkpoint_base_sizes.size(); ++checkpoint_idx) {
        uint32_t checkpoint_base_size = checkpoint_base_sizes[checkpoint_idx];
        uint32_t checkpoint_query_size = checkpoint_query_sizes[checkpoint_idx];

        if (checkpoint_base_size < current_base_size || checkpoint_query_size < current_query_size) {
            std::cerr << "Invalid checkpoint target: base=" << checkpoint_base_size
                      << " query=" << checkpoint_query_size << std::endl;
            free(full_key_data);
            free(query_train_data);
            free(query_eval_data);
            return -1;
        }

        uint32_t interval_base_begin = current_base_size;
        uint32_t interval_query_begin = current_query_size;
        uint32_t interval_key_target = checkpoint_base_size - interval_base_begin;
        uint32_t interval_query_target = checkpoint_query_size - interval_query_begin;
        uint32_t interval_steps = 0;

        while (current_base_size < checkpoint_base_size || current_query_size < checkpoint_query_size) {
            bool can_insert_key = current_base_size < checkpoint_base_size;
            bool can_insert_query = current_query_size < checkpoint_query_size;
            bool insert_key = false;

            if (can_insert_key && !can_insert_query) {
                insert_key = true;
            } else if (!can_insert_key && can_insert_query) {
                insert_key = false;
            } else {
                double key_progress = interval_key_target == 0
                                          ? 1.0
                                          : static_cast<double>(current_base_size - interval_base_begin) /
                                                static_cast<double>(interval_key_target);
                double query_progress = interval_query_target == 0
                                            ? 1.0
                                            : static_cast<double>(current_query_size - interval_query_begin) /
                                                  static_cast<double>(interval_query_target);
                insert_key = key_progress <= query_progress;
            }

            auto insert_start = std::chrono::steady_clock::now();
            if (insert_key) {
                uint32_t kid = current_base_size;
                index.AddKey(full_key_data + static_cast<size_t>(kid) * aligned_dim, insert_params);
                ++current_base_size;
            } else {
                uint32_t qid = current_query_size;
                index.AddQuery(query_train_data + static_cast<size_t>(qid) * aligned_dim, insert_params);
                ++current_query_size;
            }
            auto insert_end = std::chrono::steady_clock::now();
            double insert_seconds =
                std::chrono::duration_cast<std::chrono::duration<double>>(insert_end - insert_start).count();
            if (insert_key) {
                cumulative_key_insert_seconds += insert_seconds;
            } else {
                cumulative_query_insert_seconds += insert_seconds;
            }

            ++interval_steps;
            if (progress_interval > 0 && interval_steps % progress_interval == 0) {
                double key_progress = interval_key_target == 0
                                          ? 1.0
                                          : static_cast<double>(current_base_size - interval_base_begin) /
                                                static_cast<double>(interval_key_target);
                double query_progress = interval_query_target == 0
                                            ? 1.0
                                            : static_cast<double>(current_query_size - interval_query_begin) /
                                                  static_cast<double>(interval_query_target);
                std::cout << "[DualInsert] checkpoint_idx=" << checkpoint_idx
                          << " base=" << current_base_size << "/" << checkpoint_base_size
                          << " query=" << current_query_size << "/" << checkpoint_query_size
                          << " key_progress=" << std::fixed << std::setprecision(4) << key_progress
                          << " query_progress=" << query_progress
                          << " cumulative_key_insert_seconds=" << cumulative_key_insert_seconds
                          << " cumulative_query_insert_seconds=" << cumulative_query_insert_seconds
                          << std::endl;
            }
        }

        fs::path checkpoint_dir = fs::path(output_dir) / "checkpoints" /
                                  BuildCheckpointName(checkpoint_base_size, checkpoint_query_size);
        SaveCheckpoint(index, checkpoint_dir);

        float key_insert_pct = static_cast<float>(checkpoint_base_size - k0_num) /
                               static_cast<float>(std::max<uint32_t>(1, kstream_num));
        float query_insert_pct = static_cast<float>(checkpoint_query_size - initial_query_size) /
                                 static_cast<float>(std::max<uint32_t>(1, qtrain_num - initial_query_size));
        std::string gt_path = BuildGtPath(gt_dir, checkpoint_base_size);
        if (EvaluateAtCheckpoint(index, query_eval_data, qeval_num, qeval_dim, gt_path, L_vec, k, search_threads,
                                 checkpoint_base_size, checkpoint_query_size, key_insert_pct, query_insert_pct,
                                 build_seconds, setup_seconds, cumulative_key_insert_seconds,
                                 cumulative_query_insert_seconds, csv_out) != 0) {
            free(full_key_data);
            free(query_train_data);
            free(query_eval_data);
            return -1;
        }
    }

    FastExitSuccess(csv_out);
}
