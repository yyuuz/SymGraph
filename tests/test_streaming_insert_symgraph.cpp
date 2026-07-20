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
    for (uint32_t i = 0; i < q_num; i++) {
        std::vector<uint32_t> one_gt(gt + i * gt_dim, gt + i * gt_dim + k);
        std::vector<uint32_t> temp_res(res + i * k, res + i * k + k);
        for (auto p : one_gt) {
            if (std::find(temp_res.begin(), temp_res.end(), p) != temp_res.end()) {
                total_count++;
            }
        }
    }
    return static_cast<float>(total_count) / static_cast<float>(k * q_num);
}

std::string BuildGtPath(const std::string& gt_dir, uint32_t base_size) {
    fs::path gt_path = fs::path(gt_dir) / ("gt.eval.base_" + std::to_string(base_size) + ".ibin");
    return gt_path.string();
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
                         uint32_t search_threads, uint32_t base_size, float insert_pct, uint32_t batch_size,
                         uint32_t insert_L_pq, uint32_t M_pjbp, double insert_seconds,
                         double setup_seconds, std::ofstream& csv_out) {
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
    index.InitVisitedListPool(search_threads);

    uint32_t* res = new uint32_t[q_pts * k];
    memset(res, 0, sizeof(uint32_t) * q_pts * k);
    std::vector<std::vector<float>> res_dists(q_pts, std::vector<float>(k, 0.0f));
    uint32_t* cmps_vec = (uint32_t*)aligned_alloc(4, sizeof(uint32_t) * q_pts);
    uint32_t* hops_vec = (uint32_t*)aligned_alloc(4, sizeof(uint32_t) * q_pts);
    memset(cmps_vec, 0, sizeof(uint32_t) * q_pts);
    memset(hops_vec, 0, sizeof(uint32_t) * q_pts);

    std::cout << "\n=== Evaluate checkpoint base_size=" << base_size
              << " insert_pct=" << std::fixed << std::setprecision(4) << insert_pct << " ===" << std::endl;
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

        csv_out << base_size << "," << std::fixed << std::setprecision(6) << insert_pct << "," << batch_size << ","
                << insert_L_pq << "," << M_pjbp << "," << L_pq << "," << k << "," << qps << "," << recall << ","
                << avg_cmps << "," << avg_hops << "," << insert_seconds << "," << setup_seconds << ","
                << (insert_seconds + setup_seconds) << std::endl;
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
    std::string resume_index_path;
    std::string data_type;
    std::string dist;
    std::vector<uint32_t> checkpoint_base_sizes;
    std::vector<uint32_t> L_vec;
    uint32_t M_bridge;
    uint32_t M_q2k_update;
    uint32_t M_k2q_update;
    uint32_t M_pjbp;
    uint32_t L_pjpq;
    uint32_t cold_start_size;
    uint32_t batch_size;
    uint32_t num_threads;
    uint32_t search_threads;
    uint32_t k;
    uint32_t resume_base_size;
    double resume_insert_seconds;
    double resume_setup_seconds;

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
                           "Training query set in bin format");
        desc.add_options()("query_eval_path", po::value<std::string>(&query_eval_file)->required(),
                           "Evaluation query set in bin format");
        desc.add_options()("gt_dir", po::value<std::string>(&gt_dir)->required(),
                           "Directory containing checkpoint GT files");
        desc.add_options()("output_dir", po::value<std::string>(&output_dir)->required(),
                           "Output directory for logs/checkpoints");
        desc.add_options()("csv_path", po::value<std::string>(&csv_path)->required(),
                           "CSV path for evaluation output");
        desc.add_options()("resume_index_path", po::value<std::string>(&resume_index_path)->default_value(""),
                           "Optional checkpoint index path to resume from");
        desc.add_options()("checkpoint_base_sizes",
                           po::value<std::vector<uint32_t>>(&checkpoint_base_sizes)->multitoken()->required(),
                           "Checkpoint base sizes");
        desc.add_options()("L_pq", po::value<std::vector<uint32_t>>(&L_vec)->multitoken()->required(),
                           "Evaluation L values");
        desc.add_options()("M_bridge", po::value<uint32_t>(&M_bridge)->default_value(100),
                           "Number of bridge neighbors");
        desc.add_options()("M_q2k_update", po::value<uint32_t>(&M_q2k_update)->default_value(0),
                           "How many existing queries to update in q2k during each key insertion (0 means use M_bridge)");
        desc.add_options()("M_k2q_update", po::value<uint32_t>(&M_k2q_update)->default_value(0),
                           "How many existing keys to update in k2q during each query insertion (0 means use M_bridge)");
        desc.add_options()("M_pjbp", po::value<uint32_t>(&M_pjbp)->default_value(35),
                           "Graph max degree");
        desc.add_options()("L_pjpq", po::value<uint32_t>(&L_pjpq)->default_value(500),
                           "Insertion/build beam width");
        desc.add_options()("cold_start_size", po::value<uint32_t>(&cold_start_size)->default_value(1000),
                           "Cold start size");
        desc.add_options()("batch_size", po::value<uint32_t>(&batch_size)->default_value(25000),
                           "Insertion chunk size");
        desc.add_options()("k", po::value<uint32_t>(&k)->default_value(10), "Top-k for evaluation");
        desc.add_options()("resume_base_size", po::value<uint32_t>(&resume_base_size)->default_value(0),
                           "Current base size of the resume checkpoint");
        desc.add_options()("resume_insert_seconds", po::value<double>(&resume_insert_seconds)->default_value(0.0),
                           "Cumulative insert seconds already spent before resuming");
        desc.add_options()("resume_setup_seconds", po::value<double>(&resume_setup_seconds)->default_value(0.0),
                           "Cumulative setup seconds already spent before resuming");
        desc.add_options()("num_threads,T",
                           po::value<uint32_t>(&num_threads)->default_value(omp_get_num_procs()),
                           "Number of threads for build/insert/setup");
        desc.add_options()("search_threads", po::value<uint32_t>(&search_threads)->default_value(1),
                           "Number of threads for checkpoint search evaluation");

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
    if (num_threads == 0 || search_threads == 0) {
        std::cerr << "num_threads and search_threads must be positive" << std::endl;
        return -1;
    }

    std::sort(checkpoint_base_sizes.begin(), checkpoint_base_sizes.end());
    checkpoint_base_sizes.erase(std::unique(checkpoint_base_sizes.begin(), checkpoint_base_sizes.end()),
                                checkpoint_base_sizes.end());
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

    float* k0_data = nullptr;
    float* kstream_data = nullptr;
    float* query_train_data = nullptr;
    float* query_eval_data = nullptr;
    efanna2e::load_data<float>(key_init_file.c_str(), k0_num, key_dim0, k0_data);
    efanna2e::load_data<float>(key_stream_file.c_str(), kstream_num, key_dim1, kstream_data);
    efanna2e::load_data<float>(query_train_file.c_str(), qtrain_num, qtrain_dim, query_train_data);
    efanna2e::load_data<float>(query_eval_file.c_str(), qeval_num, qeval_dim, query_eval_data);

    if (key_dim0 != key_dim1 || key_dim0 != qtrain_dim || key_dim0 != qeval_dim) {
        std::cerr << "Aligned dimension mismatch after loading" << std::endl;
        return -1;
    }

    uint32_t aligned_dim = key_dim0;
    uint32_t total_keys = k0_num + kstream_num;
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

    bool resume_mode = !resume_index_path.empty();
    std::ofstream csv_out;
    if (resume_mode && fs::exists(csv_path)) {
        csv_out.open(csv_path, std::ios::out | std::ios::app);
    } else {
        csv_out.open(csv_path, std::ios::out);
        csv_out << "base_size,insert_pct,batch_size,insert_L_pq,M_pjbp,eval_L_pq,k,qps,recall,avg_cmps,avg_hops,"
                   "insert_seconds,setup_seconds,maintenance_seconds"
                << std::endl;
    }

    efanna2e::Parameters params;
    params.Set<uint32_t>("M_bridge", M_bridge);
    if (M_q2k_update > 0) {
        params.Set<uint32_t>("M_q2k_update", M_q2k_update);
    }
    if (M_k2q_update > 0) {
        params.Set<uint32_t>("M_k2q_update", M_k2q_update);
    }
    params.Set<uint32_t>("M_pjbp", M_pjbp);
    params.Set<uint32_t>("L_pjpq", L_pjpq);
    params.Set<uint32_t>("cold_start_size", cold_start_size);
    params.Set<uint32_t>("num_threads", num_threads);
    omp_set_num_threads(num_threads);

    efanna2e::IndexSymGraph index(aligned_dim, total_keys + qtrain_num, dist_metric);
    uint32_t current_base_size = k0_num;
    double cumulative_insert_seconds = 0.0;
    double cumulative_setup_seconds = 0.0;

    if (resume_mode) {
        if (resume_base_size == 0) {
            std::cerr << "resume_base_size must be > 0 when resume_index_path is provided" << std::endl;
            free(full_key_data);
            free(query_train_data);
            free(query_eval_data);
            return -1;
        }
        if (!fs::exists(resume_index_path)) {
            std::cerr << "Resume index does not exist: " << resume_index_path << std::endl;
            free(full_key_data);
            free(query_train_data);
            free(query_eval_data);
            return -1;
        }

        std::cout << "=== Resume SYMGRAPH from checkpoint ===" << std::endl;
        std::cout << "resume_index_path=" << resume_index_path
                  << " resume_base_size=" << resume_base_size
                  << " resume_insert_seconds=" << resume_insert_seconds
                  << " resume_setup_seconds=" << resume_setup_seconds
                  << " insert_threads=" << num_threads
                  << " search_threads=" << search_threads << std::endl;

        index.LoadIndex(resume_index_path.c_str());
        // Keep num_keys_ aligned with the checkpoint's actual base size.
        // Using total_keys here would make subsequent AddKey calls think all keys
        // are already inserted and skip the real online insertion path.
        index.SetKeyData(full_key_data, resume_base_size);
        index.SetQueryData(query_train_data, qtrain_num);
        index.ReserveKeyCapacity(total_keys, params);
        index.InitVisitedListPool(search_threads);

        current_base_size = resume_base_size;
        cumulative_insert_seconds = resume_insert_seconds;
        cumulative_setup_seconds = resume_setup_seconds;
    } else {
        std::cout << "=== Build initial SYMGRAPH on K0 ===" << std::endl;
        std::cout << "K0=" << k0_num << " Kstream=" << kstream_num << " total_keys=" << total_keys
                  << " qtrain=" << qtrain_num << " qeval=" << qeval_num << " dim=" << aligned_dim << std::endl;

        auto build_start = std::chrono::steady_clock::now();
        index.BuildSymGraph(qtrain_num, query_train_data, k0_num, full_key_data, params);
        auto build_end = std::chrono::steady_clock::now();
        double build_seconds =
            std::chrono::duration_cast<std::chrono::duration<double>>(build_end - build_start).count();
        std::cout << "Initial build seconds: " << build_seconds << std::endl;

        std::cout << "\n=== Refresh initial K0 key graph (q2k-driven) ===" << std::endl;
        auto setup_start = std::chrono::steady_clock::now();
        index.RefreshKeyGraphWithQ2K(params);
        auto setup_end = std::chrono::steady_clock::now();
        double setup_seconds =
            std::chrono::duration_cast<std::chrono::duration<double>>(setup_end - setup_start).count();
        std::cout << "Initial setup seconds: " << setup_seconds << std::endl;
        cumulative_setup_seconds += setup_seconds;

        index.ReserveKeyCapacity(total_keys, params);
        index.InitVisitedListPool(search_threads);
    }

    if (current_base_size > total_keys) {
        std::cerr << "resume/current base size exceeds total_keys" << std::endl;
        free(full_key_data);
        free(query_train_data);
        free(query_eval_data);
        return -1;
    }

    if (checkpoint_base_sizes.front() < current_base_size) {
        std::cerr << "Smallest checkpoint must be >= current base size" << std::endl;
        free(full_key_data);
        free(query_train_data);
        free(query_eval_data);
        return -1;
    }

    for (uint32_t checkpoint_base_size : checkpoint_base_sizes) {
        if (checkpoint_base_size < current_base_size || checkpoint_base_size > total_keys) {
            std::cerr << "Invalid checkpoint base size: " << checkpoint_base_size << std::endl;
            free(full_key_data);
            free(query_train_data);
            free(query_eval_data);
            return -1;
        }

        while (current_base_size < checkpoint_base_size) {
            uint32_t chunk = std::min(batch_size, checkpoint_base_size - current_base_size);
            uint32_t batch_begin = current_base_size;
            omp_set_num_threads(num_threads);
            auto insert_start = std::chrono::steady_clock::now();
            if (num_threads > 1) {
                index.SetKeyData(full_key_data, current_base_size + chunk);
#pragma omp parallel for schedule(dynamic, 64)
                for (uint32_t i = 0; i < chunk; ++i) {
                    uint32_t kid = batch_begin + i;
                    index.AddKeyWithId(full_key_data + static_cast<size_t>(kid) * aligned_dim, kid, params);
                }
            } else {
                for (uint32_t i = 0; i < chunk; ++i) {
                    uint32_t kid = current_base_size + i;
                    index.AddKey(full_key_data + static_cast<size_t>(kid) * aligned_dim, params);
                }
            }
            auto insert_end = std::chrono::steady_clock::now();
            double batch_insert_seconds =
                std::chrono::duration_cast<std::chrono::duration<double>>(insert_end - insert_start).count();
            cumulative_insert_seconds += batch_insert_seconds;
            current_base_size += chunk;

            float checkpoint_progress =
                static_cast<float>(current_base_size) / static_cast<float>(checkpoint_base_size);
            float stream_progress =
                static_cast<float>(current_base_size - k0_num) /
                static_cast<float>(std::max<uint32_t>(1, kstream_num));

            std::cout << "[InsertBatch] checkpoint=" << checkpoint_base_size
                      << " batch_keys=[" << batch_begin << ", " << current_base_size << ")"
                      << " chunk=" << chunk
                      << " checkpoint_progress=" << std::fixed << std::setprecision(4)
                      << checkpoint_progress
                      << " stream_progress=" << stream_progress
                      << " batch_seconds=" << batch_insert_seconds
                      << " cumulative_insert_seconds=" << cumulative_insert_seconds
                      << std::endl;
        }

        fs::path checkpoint_dir = fs::path(output_dir) / "checkpoints" /
                                  ("base_" + std::to_string(checkpoint_base_size));
        SaveCheckpoint(index, checkpoint_dir);

        float insert_pct = static_cast<float>(checkpoint_base_size - k0_num) /
                           static_cast<float>(std::max<uint32_t>(1, kstream_num));
        std::string gt_path = BuildGtPath(gt_dir, checkpoint_base_size);
        if (EvaluateAtCheckpoint(index, query_eval_data, qeval_num, qeval_dim, gt_path, L_vec, k, search_threads,
                                 checkpoint_base_size, insert_pct, batch_size, L_pjpq, M_pjbp,
                                 cumulative_insert_seconds, cumulative_setup_seconds, csv_out) != 0) {
            free(full_key_data);
            free(query_train_data);
            free(query_eval_data);
            return -1;
        }
    }

    // Skip destructor-heavy teardown of the full in-memory graph.
    // The process is single-purpose and the OS will reclaim memory immediately.
    FastExitSuccess(csv_out);
}
