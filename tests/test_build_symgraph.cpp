#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <boost/program_options.hpp>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "efanna2e/distance.h"
#include "efanna2e/parameters.h"
#include "efanna2e/util.h"
#include "index_symgraph.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;

namespace {

constexpr const char* kDefaultKeyData =
    "../data/clip-webvid-2.5M/base.2.5M.fbin";
constexpr const char* kDefaultTrainQueryData =
    "../data/clip-webvid-2.5M/query.train.2.5M.fbin";
constexpr const char* kDefaultEvalQueryData =
    "../data/clip-webvid-2.5M/query.10k.fbin";
constexpr const char* kDefaultGroundTruth =
    "../data/clip-webvid-2.5M/gt.10k.ibin";
constexpr const char* kDefaultIndexOutput = "../data/clip-webvid-2.5M/symgraph_webvid_2.5M_compacted.index";
constexpr const char* kDefaultEvaluationOutput = "../data/clip-webvid-2.5M/symgraph_webvid_2.5M_compacted.csv";

float ComputeRecall(uint32_t q_num, uint32_t k, uint32_t gt_dim, const uint32_t* res, const uint32_t* gt) {
    uint32_t total_count = 0;
    for (uint32_t i = 0; i < q_num; ++i) {
        std::vector<uint32_t> one_gt(gt + static_cast<size_t>(i) * gt_dim,
                                     gt + static_cast<size_t>(i) * gt_dim + k);
        std::vector<uint32_t> one_res(res + static_cast<size_t>(i) * k,
                                      res + static_cast<size_t>(i) * k + k);
        for (uint32_t id : one_gt) {
            if (std::find(one_res.begin(), one_res.end(), id) != one_res.end()) {
                ++total_count;
            }
        }
    }
    return static_cast<float>(total_count) / static_cast<float>(k * q_num);
}

efanna2e::Metric ParseMetric(const std::string& dist) {
    if (dist == "l2") {
        std::cout << "Using L2 as distance metric" << std::endl;
        return efanna2e::L2;
    }
    if (dist == "ip") {
        std::cout << "Using inner product as distance metric" << std::endl;
        return efanna2e::INNER_PRODUCT;
    }
    if (dist == "cosine") {
        std::cout << "Using cosine as distance metric" << std::endl;
        return efanna2e::COSINE;
    }
    throw std::invalid_argument("Unknown distance type: " + dist);
}

void SetSearchPrefetchParams(efanna2e::Parameters& parameters, uint32_t search_prefetch_len,
                             uint32_t search_entry_prefetch_lines,
                             uint32_t search_current_graph_prefetch_lines,
                             uint32_t search_vector_prefetch_lines,
                             uint32_t search_next_vector_prefetch_lines) {
    parameters.Set<uint32_t>("search_prefetch_len", search_prefetch_len);
    parameters.Set<uint32_t>("search_entry_prefetch_lines", search_entry_prefetch_lines);
    parameters.Set<uint32_t>("search_current_graph_prefetch_lines", search_current_graph_prefetch_lines);
    parameters.Set<uint32_t>("search_vector_prefetch_lines", search_vector_prefetch_lines);
    parameters.Set<uint32_t>("search_next_vector_prefetch_lines", search_next_vector_prefetch_lines);
}

void EnsureParentDir(const std::string& path) {
    fs::path output_path(path);
    if (output_path.has_parent_path()) {
        fs::create_directories(output_path.parent_path());
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string key_data_file = kDefaultKeyData;
    std::string train_query_data_file = kDefaultTrainQueryData;
    std::string eval_query_file = kDefaultEvalQueryData;
    std::string gt_file = kDefaultGroundTruth;
    std::string index_save_file = kDefaultIndexOutput;
    std::string evaluation_save_path = kDefaultEvaluationOutput;
    std::string data_type = "float";
    std::string dist = "cosine";
    std::vector<uint32_t> L_vec{50, 60, 70, 80, 90, 100, 120, 150, 200, 260, 320, 400, 500};
    uint32_t M_bridge = 100;
    uint32_t M_q2k_update = 0;
    uint32_t M_k2q_update = 0;
    uint32_t M = 35;
    uint32_t M_sq = 100;
    uint32_t L = 500;
    uint32_t L_edge_compaction = 500;
    uint32_t num_threads = 64;
    uint32_t search_threads = 1;
    uint32_t cold_start_size = 1000;
    uint32_t k = 10;
    uint32_t search_prefetch_len = 6;
    uint32_t search_entry_prefetch_lines = 4;
    uint32_t search_current_graph_prefetch_lines = 2;
    uint32_t search_vector_prefetch_lines = 2;
    uint32_t search_next_vector_prefetch_lines = 0;
    uint32_t enable_navigation_compaction = 1;

    po::options_description desc{"Arguments"};
    try {
        desc.add_options()("help,h", "Print information on arguments");
        desc.add_options()("data_type", po::value<std::string>(&data_type)->default_value(data_type),
                           "data type <float>");
        desc.add_options()("dist", po::value<std::string>(&dist)->default_value(dist),
                           "distance function <l2/ip/cosine>");
        desc.add_options()("key_data_path", po::value<std::string>(&key_data_file)->default_value(key_data_file),
                           "Key (base) data file in fbin format");
        desc.add_options()("query_data_path",
                           po::value<std::string>(&train_query_data_file)->default_value(train_query_data_file),
                           "Training query data file in fbin format");
        desc.add_options()("eval_query_path",
                           po::value<std::string>(&eval_query_file)->default_value(eval_query_file),
                           "Evaluation query file in fbin format");
        desc.add_options()("gt_path", po::value<std::string>(&gt_file)->default_value(gt_file),
                           "Groundtruth file in ibin format");
        desc.add_options()("index_save_path", po::value<std::string>(&index_save_file)->default_value(index_save_file),
                           "Path for saving the compacted full SymGraph index");
        desc.add_options()("evaluation_save_path",
                           po::value<std::string>(&evaluation_save_path)->default_value(evaluation_save_path),
                           "Path for saving search evaluation CSV");
        desc.add_options()("M_bridge", po::value<uint32_t>(&M_bridge)->default_value(M_bridge),
                           "Number of cross-modal neighbors stored in each bridge");
        desc.add_options()("M_q2k_update", po::value<uint32_t>(&M_q2k_update)->default_value(M_q2k_update),
                           "How many existing queries to update in q2k during each key insertion");
        desc.add_options()("M_k2q_update", po::value<uint32_t>(&M_k2q_update)->default_value(M_k2q_update),
                           "How many existing keys to update in k2q during each query insertion");
        desc.add_options()("M", po::value<uint32_t>(&M)->default_value(M),
                           "Degree bound for auxiliary and navigation neighbor lists");
        desc.add_options()("M_sq", po::value<uint32_t>(&M_sq)->default_value(M_sq),
                           "Number of q2k bridge entries used by edge compaction");
        desc.add_options()("L", po::value<uint32_t>(&L)->default_value(L),
                           "Beam width for index construction");
        desc.add_options()("L_edge_compaction",
                           po::value<uint32_t>(&L_edge_compaction)->default_value(L_edge_compaction),
                           "Beam width for navigation compaction");
        desc.add_options()("enable_navigation_compaction",
                           po::value<uint32_t>(&enable_navigation_compaction)->default_value(enable_navigation_compaction),
                           "Whether edge compaction also rebuilds navigation edges");
        desc.add_options()("cold_start_size", po::value<uint32_t>(&cold_start_size)->default_value(cold_start_size),
                           "Number of vectors from each modality used for cold start");
        desc.add_options()("L_pq", po::value<std::vector<uint32_t>>(&L_vec)->multitoken()->default_value(
                               L_vec, "50 60 70 80 90 100 120 150 200 260 320 400 500"),
                           "Beam widths for serving-time search");
        desc.add_options()("k", po::value<uint32_t>(&k)->default_value(k), "k nearest neighbors");
        desc.add_options()("num_threads,T", po::value<uint32_t>(&num_threads)->default_value(num_threads),
                           "Number of threads used for build and edge compaction");
        desc.add_options()("search_threads", po::value<uint32_t>(&search_threads)->default_value(search_threads),
                           "Number of threads used for search evaluation");
        desc.add_options()("search_prefetch_len",
                           po::value<uint32_t>(&search_prefetch_len)->default_value(search_prefetch_len),
                           "Rolling prefetch window length for future candidate vectors");
        desc.add_options()("search_entry_prefetch_lines",
                           po::value<uint32_t>(&search_entry_prefetch_lines)->default_value(search_entry_prefetch_lines),
                           "Number of T0 cache lines to prefetch for the entry point vector");
        desc.add_options()("search_current_graph_prefetch_lines",
                           po::value<uint32_t>(&search_current_graph_prefetch_lines)
                               ->default_value(search_current_graph_prefetch_lines),
                           "Number of T0 cache lines to prefetch for the current adjacency list");
        desc.add_options()("search_vector_prefetch_lines",
                           po::value<uint32_t>(&search_vector_prefetch_lines)->default_value(search_vector_prefetch_lines),
                           "Number of T1 cache lines to prefetch for future candidate vectors");
        desc.add_options()("search_next_vector_prefetch_lines",
                           po::value<uint32_t>(&search_next_vector_prefetch_lines)
                               ->default_value(search_next_vector_prefetch_lines),
                           "Number of T1 cache lines to prefetch for the next frontier vector");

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
        std::cerr << "Only float fbin input is supported by this driver; got: " << data_type << std::endl;
        return -1;
    }
    if (search_threads == 0 || num_threads == 0) {
        std::cerr << "Thread counts must be positive" << std::endl;
        return -1;
    }

    efanna2e::Metric dist_metric;
    try {
        dist_metric = ParseMetric(dist);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << std::endl;
        return -1;
    }

    std::cout << "=== SymGraph WebVid build, edge compaction, and search ===" << std::endl;
    std::cout << "Key data: " << key_data_file << std::endl;
    std::cout << "Training query data: " << train_query_data_file << std::endl;
    std::cout << "Eval query data: " << eval_query_file << std::endl;
    std::cout << "Ground truth: " << gt_file << std::endl;
    std::cout << "Index output: " << index_save_file << std::endl;
    std::cout << "Evaluation output: " << evaluation_save_path << std::endl;

    uint32_t key_num, key_dim, train_query_num, train_query_dim;
    efanna2e::load_meta<float>(key_data_file.c_str(), key_num, key_dim);
    efanna2e::load_meta<float>(train_query_data_file.c_str(), train_query_num, train_query_dim);
    if (key_dim != train_query_dim) {
        std::cerr << "Dimension mismatch: key_dim=" << key_dim
                  << ", train_query_dim=" << train_query_dim << std::endl;
        return -1;
    }

    float* key_data = nullptr;
    float* train_query_data = nullptr;
    efanna2e::load_data<float>(key_data_file.c_str(), key_num, key_dim, key_data);
    efanna2e::load_data<float>(train_query_data_file.c_str(), train_query_num, train_query_dim, train_query_data);

    const uint32_t build_M = std::max<uint32_t>(1, M / 2);

    efanna2e::Parameters build_params;
    build_params.Set<uint32_t>("M_bridge", M_bridge);
    if (M_q2k_update > 0) {
        build_params.Set<uint32_t>("M_q2k_update", M_q2k_update);
    }
    if (M_k2q_update > 0) {
        build_params.Set<uint32_t>("M_k2q_update", M_k2q_update);
    }
    build_params.Set<uint32_t>("M", build_M);
    build_params.Set<uint32_t>("M_sq", M_sq);
    build_params.Set<uint32_t>("L", L);
    build_params.Set<uint32_t>("cold_start_size", cold_start_size);
    build_params.Set<uint32_t>("num_threads", num_threads);

    efanna2e::Parameters compaction_params = build_params;
    compaction_params.Set<uint32_t>("M", M);
    compaction_params.Set<uint32_t>("L_edge_compaction", L_edge_compaction);
    compaction_params.Set<uint32_t>("enable_navigation_compaction", enable_navigation_compaction);

    std::cout << "Build parameters: M_bridge=" << M_bridge
              << ", M_q2k_update=" << (M_q2k_update > 0 ? M_q2k_update : M_bridge)
              << ", M_k2q_update=" << (M_k2q_update > 0 ? M_k2q_update : M_bridge)
              << ", M=" << M
              << ", build_M=" << build_M
              << ", M_sq=" << M_sq
              << ", L=" << L
              << ", L_edge_compaction=" << L_edge_compaction
              << ", cold_start_size=" << cold_start_size
              << ", num_threads=" << num_threads << std::endl;

    efanna2e::IndexSymGraph index(key_dim, static_cast<size_t>(key_num) + train_query_num, dist_metric);

    omp_set_num_threads(num_threads);
    auto build_start = std::chrono::high_resolution_clock::now();
    index.BuildSymGraph(train_query_num, train_query_data, key_num, key_data, build_params);
    auto build_end = std::chrono::high_resolution_clock::now();
    double build_seconds = std::chrono::duration<double>(build_end - build_start).count();
    std::cout << "Build seconds: " << build_seconds << std::endl;

    auto compaction_start = std::chrono::high_resolution_clock::now();
    index.EdgeCompactionWithQ2K(compaction_params);
    auto compaction_end = std::chrono::high_resolution_clock::now();
    double compaction_seconds = std::chrono::duration<double>(compaction_end - compaction_start).count();
    std::cout << "Edge compaction seconds: " << compaction_seconds << std::endl;

    EnsureParentDir(index_save_file);
    index.SaveIndex(index_save_file.c_str());

    uint32_t eval_query_num, eval_query_dim;
    efanna2e::load_meta<float>(eval_query_file.c_str(), eval_query_num, eval_query_dim);
    if (eval_query_dim != key_dim) {
        std::cerr << "Dimension mismatch: key_dim=" << key_dim
                  << ", eval_query_dim=" << eval_query_dim << std::endl;
        return -1;
    }
    float* eval_query_data = nullptr;
    efanna2e::load_data<float>(eval_query_file.c_str(), eval_query_num, eval_query_dim, eval_query_data);

    uint32_t gt_pts, gt_dim;
    uint32_t* gt_ids = nullptr;
    float* gt_dists = nullptr;
    efanna2e::load_gt_meta<uint32_t>(gt_file.c_str(), gt_pts, gt_dim);
    efanna2e::load_gt_data_with_dist<uint32_t, float>(gt_file.c_str(), gt_pts, gt_dim, gt_ids, gt_dists);
    if (gt_pts < eval_query_num) {
        std::cerr << "Ground truth has fewer queries than eval set: gt_pts=" << gt_pts
                  << ", eval_query_num=" << eval_query_num << std::endl;
        return -1;
    }
    if (gt_dim < k) {
        std::cerr << "Ground truth dimension must be >= k: gt_dim=" << gt_dim << ", k=" << k << std::endl;
        return -1;
    }

    efanna2e::IndexSymGraph search_index(key_dim, key_num, dist_metric);
    std::cout << "Loading search index: " << index_save_file << std::endl;
    search_index.LoadSearchIndex(index_save_file.c_str());
    search_index.SetKeyData(key_data, key_num);

    if (search_index.need_normalize) {
        std::cout << "Normalizing evaluation queries" << std::endl;
        for (uint32_t i = 0; i < eval_query_num; ++i) {
            efanna2e::normalize<float>(eval_query_data + static_cast<size_t>(i) * eval_query_dim, eval_query_dim);
        }
    }

    efanna2e::Parameters search_params;
    search_params.Set<uint32_t>("num_threads", search_threads);
    SetSearchPrefetchParams(search_params, search_prefetch_len, search_entry_prefetch_lines,
                            search_current_graph_prefetch_lines, search_vector_prefetch_lines,
                            search_next_vector_prefetch_lines);

    omp_set_num_threads(search_threads);
    search_index.InitVisitedListPool(search_threads);

    EnsureParentDir(evaluation_save_path);
    std::ofstream evaluation_out;
    if (!evaluation_save_path.empty()) {
        evaluation_out.open(evaluation_save_path, std::ios::out);
        evaluation_out << "L_pq,QPS,avg_cmps,mean_latency_ms,recall@" << k << ",avg_hops" << std::endl;
    }

    uint32_t* res = new uint32_t[static_cast<size_t>(eval_query_num) * k];
    std::vector<std::vector<float>> res_dists(eval_query_num, std::vector<float>(k, 0.0f));
    uint32_t* cmps_vec = static_cast<uint32_t*>(aligned_alloc(4, sizeof(uint32_t) * eval_query_num));
    uint32_t* hops_vec = static_cast<uint32_t*>(aligned_alloc(4, sizeof(uint32_t) * eval_query_num));

    std::cout << "Using search threads: " << search_threads << std::endl;
    std::cout << "L_pq\t\tQPS\t\t\tavg_cmps\tmean_latency\trecall@" << k << "\tavg_hops" << std::endl;

    for (uint32_t L_pq : L_vec) {
        if (L_pq < k) {
            std::cout << "Skip L_pq=" << L_pq << " because it is smaller than k=" << k << std::endl;
            continue;
        }

        std::fill(res, res + static_cast<size_t>(eval_query_num) * k, 0);
        std::fill(cmps_vec, cmps_vec + eval_query_num, 0);
        std::fill(hops_vec, hops_vec + eval_query_num, 0);
        search_params.Set<uint32_t>("L_pq", L_pq);

        for (size_t i = 0; i < std::min<size_t>(100, eval_query_num); ++i) {
            size_t qid = i;
            search_index.SearchKey(eval_query_data + i * eval_query_dim, k, qid, search_params,
                                   res + i * k, res_dists[i]);
        }

        auto search_start = std::chrono::high_resolution_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < eval_query_num; ++i) {
            size_t qid = i;
            auto ret = search_index.SearchKey(eval_query_data + i * eval_query_dim, k, qid, search_params,
                                              res + i * k, res_dists[i]);
            cmps_vec[i] = ret.first;
            hops_vec[i] = ret.second;
        }
        auto search_end = std::chrono::high_resolution_clock::now();

        double search_seconds = std::chrono::duration<double>(search_end - search_start).count();
        float qps = static_cast<float>(eval_query_num / search_seconds);
        float recall = ComputeRecall(eval_query_num, k, gt_dim, res, gt_ids);

        float avg_cmps = 0.0f;
        float avg_hops = 0.0f;
        for (uint32_t i = 0; i < eval_query_num; ++i) {
            avg_cmps += cmps_vec[i];
            avg_hops += hops_vec[i];
        }
        avg_cmps /= eval_query_num;
        avg_hops /= eval_query_num;
        float mean_latency_ms = static_cast<float>((search_seconds * 1000.0) / eval_query_num);

        std::cout << L_pq << "\t\t" << qps << "\t\t" << avg_cmps << "\t\t"
                  << mean_latency_ms << "\t\t" << recall << "\t\t" << avg_hops << std::endl;

        if (evaluation_out.is_open()) {
            evaluation_out << L_pq << "," << qps << "," << avg_cmps << ","
                           << mean_latency_ms << "," << recall << "," << avg_hops << std::endl;
        }
    }

    if (evaluation_out.is_open()) {
        evaluation_out.close();
    }

    delete[] res;
    free(cmps_vec);
    free(hops_vec);
    free(key_data);
    free(train_query_data);
    free(eval_query_data);
    delete[] gt_ids;
    delete[] gt_dists;

    std::cout << "Done. Index: " << index_save_file
              << ", evaluation: " << evaluation_save_path << std::endl;
    return 0;
}
