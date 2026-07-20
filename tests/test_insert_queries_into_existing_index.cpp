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

int EvaluateSearch(efanna2e::IndexSymGraph& index, const float* query_eval_data, uint32_t q_pts, uint32_t q_dim,
                   const std::string& gt_path, const std::vector<uint32_t>& L_vec, uint32_t k,
                   uint32_t search_threads, const std::string& csv_path) {
    if (gt_path.empty()) {
        return 0;
    }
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
    uint32_t* cmps_vec = static_cast<uint32_t*>(aligned_alloc(4, sizeof(uint32_t) * q_pts));
    uint32_t* hops_vec = static_cast<uint32_t*>(aligned_alloc(4, sizeof(uint32_t) * q_pts));
    memset(cmps_vec, 0, sizeof(uint32_t) * q_pts);
    memset(hops_vec, 0, sizeof(uint32_t) * q_pts);

    std::ofstream csv_out;
    if (!csv_path.empty()) {
        csv_out.open(csv_path, std::ios::out);
        csv_out << "L_pq,QPS,avg_cmps,mean_latency_ms,recall@" << k << ",avg_hops" << std::endl;
    }

    std::cout << "\n=== Search Evaluation ===" << std::endl;
    std::cout << "L_pq\tQPS\tavg_cmps\tmean_latency_ms\trecall@" << k << "\tavg_hops" << std::endl;

    for (uint32_t L_pq : L_vec) {
        if (k > L_pq) {
            continue;
        }
        search_params.Set<uint32_t>("L_pq", L_pq);

        for (size_t i = 0; i < std::min<size_t>(100, q_pts); ++i) {
            index.SearchKey(query_eval_data + i * q_dim, k, i, search_params, res + i * k, res_dists[i]);
        }

        auto start = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < q_pts; ++i) {
            auto ret = index.SearchKey(query_eval_data + i * q_dim, k, i, search_params, res + i * k, res_dists[i]);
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

        if (csv_out.is_open()) {
            csv_out << L_pq << "," << qps << "," << avg_cmps << ","
                    << (static_cast<double>(diff_ms) / q_pts) << "," << recall << "," << avg_hops << std::endl;
        }
    }

    if (csv_out.is_open()) {
        csv_out.close();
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
    std::string index_path;
    std::string key_data_path;
    std::string query_train_path;
    std::string query_eval_path;
    std::string gt_path;
    std::string output_index_path;
    std::string output_proj_path;
    std::string output_dir;
    std::string eval_csv_path;
    std::string data_type;
    std::string dist;
    std::vector<uint32_t> L_vec;
    std::vector<uint32_t> checkpoint_query_sizes;
    uint32_t M_bridge;
    uint32_t M_pjbp;
    uint32_t L_pjpq;
    uint32_t target_query_size;
    uint32_t insert_threads;
    uint32_t search_threads;
    uint32_t k;
    uint32_t progress_interval;
    uint32_t query_local_key_repair_M_sq;
    bool enable_query_local_key_repair;

    po::options_description desc{"Arguments"};
    try {
        desc.add_options()("help,h", "Print information on arguments");
        desc.add_options()("data_type", po::value<std::string>(&data_type)->required(),
                           "data type <int8/uint8/float>");
        desc.add_options()("dist", po::value<std::string>(&dist)->required(),
                           "distance function <l2/ip/cosine>");
        desc.add_options()("index_path", po::value<std::string>(&index_path)->required(),
                           "Existing SYMGRAPH full index path");
        desc.add_options()("key_data_path", po::value<std::string>(&key_data_path)->required(),
                           "Full key data file in bin format");
        desc.add_options()("query_train_path", po::value<std::string>(&query_train_path)->required(),
                           "Full train query file in bin format");
        desc.add_options()("query_eval_path", po::value<std::string>(&query_eval_path)->default_value(""),
                           "Evaluation query file in bin format");
        desc.add_options()("gt_path", po::value<std::string>(&gt_path)->default_value(""),
                           "Groundtruth file in bin format");
        desc.add_options()("output_index_path", po::value<std::string>(&output_index_path)->default_value(""),
                           "Optional output full index path");
        desc.add_options()("output_proj_path", po::value<std::string>(&output_proj_path)->default_value(""),
                           "Optional output projection index path");
        desc.add_options()("output_dir", po::value<std::string>(&output_dir)->default_value(""),
                           "Optional root directory for checkpointed outputs");
        desc.add_options()("eval_csv_path", po::value<std::string>(&eval_csv_path)->default_value(""),
                           "Optional CSV path for search evaluation");
        desc.add_options()("L_pq", po::value<std::vector<uint32_t>>(&L_vec)->multitoken(),
                           "Search L values for final evaluation");
        desc.add_options()("checkpoint_query_sizes",
                           po::value<std::vector<uint32_t>>(&checkpoint_query_sizes)->multitoken(),
                           "Checkpoint total query sizes; save/evaluate after each checkpoint");
        desc.add_options()("M_bridge", po::value<uint32_t>(&M_bridge)->default_value(100),
                           "Number of bridge neighbors");
        desc.add_options()("M_pjbp", po::value<uint32_t>(&M_pjbp)->default_value(35),
                           "Graph max degree");
        desc.add_options()("L_pjpq", po::value<uint32_t>(&L_pjpq)->default_value(500),
                           "Insertion/build beam width");
        desc.add_options()("target_query_size", po::value<uint32_t>(&target_query_size)->default_value(0),
                           "Insert queries until this total query count (0 means insert all remaining)");
        desc.add_options()("insert_threads", po::value<uint32_t>(&insert_threads)->default_value(1),
                           "Thread count recorded in parameters for insertion path");
        desc.add_options()("search_threads", po::value<uint32_t>(&search_threads)->default_value(1),
                           "Search threads for final evaluation");
        desc.add_options()("k", po::value<uint32_t>(&k)->default_value(10), "Top-k for final evaluation");
        desc.add_options()("progress_interval", po::value<uint32_t>(&progress_interval)->default_value(10000),
                           "Print progress every N inserted queries");
        desc.add_options()("enable_query_local_key_repair",
                           po::bool_switch(&enable_query_local_key_repair)->default_value(false),
                           "Run query-triggered local key repair after each query insertion");
        desc.add_options()("query_local_key_repair_M_sq",
                           po::value<uint32_t>(&query_local_key_repair_M_sq)->default_value(0),
                           "How many residual q2k keys to inject into the anchor key auxiliary pool");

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

    if (!fs::exists(index_path)) {
        std::cerr << "Index does not exist: " << index_path << std::endl;
        return -1;
    }

    uint32_t key_num, key_dim;
    uint32_t qtrain_num, qtrain_dim;
    efanna2e::load_meta<float>(key_data_path.c_str(), key_num, key_dim);
    efanna2e::load_meta<float>(query_train_path.c_str(), qtrain_num, qtrain_dim);
    if (key_dim != qtrain_dim) {
        std::cerr << "Dimension mismatch between key and query train files" << std::endl;
        return -1;
    }

    float* key_data = nullptr;
    float* query_train_data = nullptr;
    efanna2e::load_data<float>(key_data_path.c_str(), key_num, key_dim, key_data);
    efanna2e::load_data<float>(query_train_path.c_str(), qtrain_num, qtrain_dim, query_train_data);

    uint32_t qeval_num = 0;
    uint32_t qeval_dim = 0;
    float* query_eval_data = nullptr;
    if (!query_eval_path.empty()) {
        efanna2e::load_meta<float>(query_eval_path.c_str(), qeval_num, qeval_dim);
        efanna2e::load_data<float>(query_eval_path.c_str(), qeval_num, qeval_dim, query_eval_data);
        if (qeval_dim != key_dim) {
            std::cerr << "Dimension mismatch between eval query and key files" << std::endl;
            free(key_data);
            free(query_train_data);
            free(query_eval_data);
            return -1;
        }
    }

    efanna2e::IndexSymGraph index(key_dim, key_num + qtrain_num, dist_metric);
    std::cout << "Loading existing index: " << index_path << std::endl;
    index.LoadIndex(index_path.c_str());

    if (index.need_normalize) {
        std::cout << "Normalizing key/train/eval query data for cosine index" << std::endl;
        for (uint32_t i = 0; i < key_num; ++i) {
            efanna2e::normalize<float>(key_data + static_cast<size_t>(i) * key_dim, key_dim);
        }
        for (uint32_t i = 0; i < qtrain_num; ++i) {
            efanna2e::normalize<float>(query_train_data + static_cast<size_t>(i) * qtrain_dim, qtrain_dim);
        }
        for (uint32_t i = 0; i < qeval_num; ++i) {
            efanna2e::normalize<float>(query_eval_data + static_cast<size_t>(i) * qeval_dim, qeval_dim);
        }
    }

    uint32_t existing_queries = index.GetNumQueries();
    if (existing_queries > qtrain_num) {
        std::cerr << "Index query count exceeds provided full query file: " << existing_queries
                  << " > " << qtrain_num << std::endl;
        free(key_data);
        free(query_train_data);
        free(query_eval_data);
        return -1;
    }

    uint32_t final_target_queries = target_query_size == 0 ? qtrain_num : target_query_size;
    if (final_target_queries < existing_queries || final_target_queries > qtrain_num) {
        std::cerr << "target_query_size must be in [" << existing_queries << ", " << qtrain_num << "]" << std::endl;
        free(key_data);
        free(query_train_data);
        free(query_eval_data);
        return -1;
    }

    index.SetKeyData(key_data, key_num);
    index.SetQueryData(query_train_data, qtrain_num);

    efanna2e::Parameters insert_params;
    insert_params.Set<uint32_t>("M_bridge", M_bridge);
    insert_params.Set<uint32_t>("M_pjbp", M_pjbp);
    insert_params.Set<uint32_t>("L_pjpq", L_pjpq);
    insert_params.Set<uint32_t>("num_threads", insert_threads);
    if (enable_query_local_key_repair) {
        insert_params.Set<uint32_t>("enable_query_local_key_repair", 1);
    }
    if (query_local_key_repair_M_sq > 0) {
        insert_params.Set<uint32_t>("query_local_key_repair_M_sq", query_local_key_repair_M_sq);
    }

    index.ReserveQueryCapacity(final_target_queries, insert_params);
    index.InitVisitedListPool(search_threads);

    bool use_checkpoints = !checkpoint_query_sizes.empty();
    if (use_checkpoints) {
        std::sort(checkpoint_query_sizes.begin(), checkpoint_query_sizes.end());
        for (uint32_t checkpoint_q : checkpoint_query_sizes) {
            if (checkpoint_q < existing_queries || checkpoint_q > final_target_queries) {
                std::cerr << "checkpoint_query_sizes must be in [" << existing_queries
                          << ", " << final_target_queries << "]" << std::endl;
                free(key_data);
                free(query_train_data);
                free(query_eval_data);
                return -1;
            }
        }
    }

    std::cout << "=== Insert queries into existing index ===" << std::endl;
    std::cout << "existing_queries=" << existing_queries
              << " target_queries=" << final_target_queries
              << " remaining=" << (final_target_queries - existing_queries)
              << " insert_threads=" << insert_threads
              << " enable_query_local_key_repair=" << (enable_query_local_key_repair ? 1 : 0)
              << " query_local_key_repair_M_sq="
              << (query_local_key_repair_M_sq > 0 ? query_local_key_repair_M_sq : M_bridge)
              << std::endl;

    double total_insert_seconds = 0.0;
    uint32_t current_queries = existing_queries;

    auto save_and_eval = [&](uint32_t checkpoint_queries, const std::string& ckpt_dir_override,
                             const std::string& csv_override) -> int {
        std::string local_output_index = output_index_path;
        std::string local_output_proj = output_proj_path;
        std::string local_eval_csv = eval_csv_path;

        if (!ckpt_dir_override.empty()) {
            fs::create_directories(ckpt_dir_override);
            local_output_index = (fs::path(ckpt_dir_override) / "symgraph.index").string();
            local_output_proj = (fs::path(ckpt_dir_override) / "symgraph_proj.index").string();
            local_eval_csv = csv_override;
        }

        if (!local_output_index.empty()) {
            fs::create_directories(fs::path(local_output_index).parent_path());
            index.SaveIndex(local_output_index.c_str());
        }
        if (!local_output_proj.empty()) {
            fs::create_directories(fs::path(local_output_proj).parent_path());
            index.SaveProjectionGraph(local_output_proj.c_str());
        }
        if (!query_eval_path.empty() && !gt_path.empty() && !L_vec.empty()) {
            if (!local_eval_csv.empty()) {
                fs::create_directories(fs::path(local_eval_csv).parent_path());
            }
            return EvaluateSearch(index, query_eval_data, qeval_num, qeval_dim, gt_path, L_vec, k,
                                  search_threads, local_eval_csv);
        }
        return 0;
    };

    if (use_checkpoints) {
        for (uint32_t checkpoint_queries : checkpoint_query_sizes) {
            if (checkpoint_queries > current_queries) {
                auto insert_start = std::chrono::steady_clock::now();
                index.BatchAddQueriesWithIds(current_queries, checkpoint_queries, insert_params);
                auto insert_end = std::chrono::steady_clock::now();
                double insert_seconds =
                    std::chrono::duration_cast<std::chrono::duration<double>>(insert_end - insert_start).count();
                total_insert_seconds += insert_seconds;

                std::cout << "[Checkpoint] inserted_queries=" << (checkpoint_queries - current_queries)
                          << " total_queries=" << checkpoint_queries
                          << " interval_seconds=" << insert_seconds
                          << " total_insert_seconds=" << total_insert_seconds << std::endl;
                current_queries = checkpoint_queries;
            }

            std::string ckpt_dir;
            std::string ckpt_csv;
            if (!output_dir.empty()) {
                ckpt_dir = (fs::path(output_dir) / ("query_" + std::to_string(checkpoint_queries))).string();
                ckpt_csv = (fs::path(ckpt_dir) / "search.csv").string();
            }
            if (save_and_eval(checkpoint_queries, ckpt_dir, ckpt_csv) != 0) {
                free(key_data);
                free(query_train_data);
                free(query_eval_data);
                return -1;
            }
        }
    } else {
        if (final_target_queries > current_queries) {
            auto insert_start = std::chrono::steady_clock::now();
            index.BatchAddQueriesWithIds(current_queries, final_target_queries, insert_params);
            auto insert_end = std::chrono::steady_clock::now();
            total_insert_seconds =
                std::chrono::duration_cast<std::chrono::duration<double>>(insert_end - insert_start).count();
            current_queries = final_target_queries;
        }

        std::cout << "Inserted " << (final_target_queries - existing_queries)
                  << " queries in " << total_insert_seconds << " seconds" << std::endl;
        if (final_target_queries > existing_queries) {
            std::cout << "Average query insert time: "
                      << (total_insert_seconds * 1000.0 /
                          static_cast<double>(final_target_queries - existing_queries))
                      << " ms/query" << std::endl;
        }

        if (save_and_eval(current_queries, "", "") != 0) {
            free(key_data);
            free(query_train_data);
            free(query_eval_data);
            return -1;
        }
    }

    free(key_data);
    free(query_train_data);
    free(query_eval_data);
    return 0;
}
