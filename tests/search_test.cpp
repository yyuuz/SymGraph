#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <boost/program_options.hpp>
#include <chrono>
#include <cstdlib>
#include <cstring>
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

constexpr const char* kDefaultIndexPath = "../data/clip-webvid-2.5M/symgraph_webvid_2.5M_compacted.index";
constexpr const char* kDefaultKeyData =
    "../data/clip-webvid-2.5M/base.2.5M.fbin";
constexpr const char* kDefaultEvalQueryData =
    "../data/clip-webvid-2.5M/query.10k.fbin";
constexpr const char* kDefaultGroundTruth =
    "../data/clip-webvid-2.5M/gt.10k.ibin";
constexpr const char* kDefaultEvaluationOutput = "../data/clip-webvid-2.5M/search_test_webvid_2.5M.csv";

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
    std::string index_path = kDefaultIndexPath;
    std::string key_data_path = kDefaultKeyData;
    std::string query_path = kDefaultEvalQueryData;
    std::string gt_path = kDefaultGroundTruth;
    std::string evaluation_save_path = kDefaultEvaluationOutput;
    std::string data_type = "float";
    std::string dist = "cosine";
    std::vector<uint32_t> L_vec{50, 60, 70, 80, 90, 100, 120, 150, 200, 260, 320, 400, 500};
    uint32_t num_threads = 1;
    uint32_t k = 10;
    uint32_t search_prefetch_len = 6;
    uint32_t search_entry_prefetch_lines = 4;
    uint32_t search_current_graph_prefetch_lines = 2;
    uint32_t search_vector_prefetch_lines = 2;
    uint32_t search_next_vector_prefetch_lines = 0;

    po::options_description desc{"Arguments"};
    try {
        desc.add_options()("help,h", "Print information on arguments");
        desc.add_options()("data_type", po::value<std::string>(&data_type)->default_value(data_type),
                           "data type <float>");
        desc.add_options()("dist", po::value<std::string>(&dist)->default_value(dist),
                           "distance function <l2/ip/cosine>");
        desc.add_options()("index_path", po::value<std::string>(&index_path)->default_value(index_path),
                           "Input full SymGraph index; only the key graph is loaded");
        desc.add_options()("key_data_path", po::value<std::string>(&key_data_path)->default_value(key_data_path),
                           "Key vectors in fbin format");
        desc.add_options()("query_path", po::value<std::string>(&query_path)->default_value(query_path),
                           "Evaluation query vectors in fbin format");
        desc.add_options()("gt_path", po::value<std::string>(&gt_path)->default_value(gt_path),
                           "Groundtruth file in ibin format");
        desc.add_options()("evaluation_save_path",
                           po::value<std::string>(&evaluation_save_path)->default_value(evaluation_save_path),
                           "Path for saving search evaluation CSV");
        desc.add_options()("L_pq", po::value<std::vector<uint32_t>>(&L_vec)->multitoken()->default_value(
                               L_vec, "50 60 70 80 90 100 120 150 200 260 320 400 500"),
                           "Beam widths for serving-time search");
        desc.add_options()("k", po::value<uint32_t>(&k)->default_value(k), "k nearest neighbors");
        desc.add_options()("num_threads,T", po::value<uint32_t>(&num_threads)->default_value(num_threads),
                           "Number of search threads");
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
    if (num_threads == 0) {
        std::cerr << "num_threads must be positive" << std::endl;
        return -1;
    }
    if (!fs::exists(index_path)) {
        std::cerr << "Input index does not exist: " << index_path << std::endl;
        return -1;
    }

    efanna2e::Metric dist_metric;
    try {
        dist_metric = ParseMetric(dist);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << std::endl;
        return -1;
    }

    uint32_t key_num, key_dim;
    uint32_t query_num, query_dim;
    efanna2e::load_meta<float>(key_data_path.c_str(), key_num, key_dim);
    efanna2e::load_meta<float>(query_path.c_str(), query_num, query_dim);
    if (key_dim != query_dim) {
        std::cerr << "Dimension mismatch: key_dim=" << key_dim
                  << ", query_dim=" << query_dim << std::endl;
        return -1;
    }

    std::cout << "=== SymGraph search test ===" << std::endl;
    std::cout << "Index: " << index_path << std::endl;
    std::cout << "Key data: " << key_data_path << std::endl;
    std::cout << "Query data: " << query_path << std::endl;
    std::cout << "Ground truth: " << gt_path << std::endl;
    std::cout << "Evaluation output: " << evaluation_save_path << std::endl;

    float* query_data = nullptr;
    efanna2e::load_data<float>(query_path.c_str(), query_num, query_dim, query_data);

    uint32_t gt_pts, gt_dim;
    uint32_t* gt_ids = nullptr;
    float* gt_dists = nullptr;
    efanna2e::load_gt_meta<uint32_t>(gt_path.c_str(), gt_pts, gt_dim);
    efanna2e::load_gt_data_with_dist<uint32_t, float>(gt_path.c_str(), gt_pts, gt_dim, gt_ids, gt_dists);
    if (gt_pts < query_num) {
        std::cerr << "Ground truth has fewer queries than eval set: gt_pts=" << gt_pts
                  << ", query_num=" << query_num << std::endl;
        free(query_data);
        delete[] gt_ids;
        delete[] gt_dists;
        return -1;
    }
    if (gt_dim < k) {
        std::cerr << "Ground truth dimension must be >= k: gt_dim=" << gt_dim << ", k=" << k << std::endl;
        free(query_data);
        delete[] gt_ids;
        delete[] gt_dists;
        return -1;
    }

    efanna2e::IndexSymGraph index(key_dim, key_num, dist_metric);
    std::cout << "Loading search index with LoadSearchIndex: " << index_path << std::endl;
    index.LoadSearchIndex(index_path.c_str());
    index.LoadKeyData(key_data_path.c_str());

    if (index.need_normalize) {
        std::cout << "Normalizing evaluation queries" << std::endl;
        for (uint32_t i = 0; i < query_num; ++i) {
            efanna2e::normalize<float>(query_data + static_cast<size_t>(i) * query_dim, query_dim);
        }
    }

    efanna2e::Parameters search_params;
    search_params.Set<uint32_t>("num_threads", num_threads);
    SetSearchPrefetchParams(search_params, search_prefetch_len, search_entry_prefetch_lines,
                            search_current_graph_prefetch_lines, search_vector_prefetch_lines,
                            search_next_vector_prefetch_lines);

    omp_set_num_threads(num_threads);
    index.InitVisitedListPool(num_threads);

    EnsureParentDir(evaluation_save_path);
    std::ofstream evaluation_out;
    if (!evaluation_save_path.empty()) {
        evaluation_out.open(evaluation_save_path, std::ios::out);
        evaluation_out << "L_pq,QPS,avg_cmps,mean_latency_ms,recall@" << k << ",avg_hops" << std::endl;
    }

    uint32_t* res = new uint32_t[static_cast<size_t>(query_num) * k];
    std::vector<std::vector<float>> res_dists(query_num, std::vector<float>(k, 0.0f));
    uint32_t* cmps_vec = static_cast<uint32_t*>(aligned_alloc(4, sizeof(uint32_t) * query_num));
    uint32_t* hops_vec = static_cast<uint32_t*>(aligned_alloc(4, sizeof(uint32_t) * query_num));

    std::cout << "Using search threads: " << num_threads << std::endl;
    std::cout << "k: " << k << std::endl;
    std::cout << "L_pq\t\tQPS\t\t\tavg_cmps\tmean_latency\trecall@" << k << "\tavg_hops" << std::endl;

    for (uint32_t L_pq : L_vec) {
        if (L_pq < k) {
            std::cout << "Skip L_pq=" << L_pq << " because it is smaller than k=" << k << std::endl;
            continue;
        }

        std::fill(res, res + static_cast<size_t>(query_num) * k, 0);
        std::fill(cmps_vec, cmps_vec + query_num, 0);
        std::fill(hops_vec, hops_vec + query_num, 0);
        search_params.Set<uint32_t>("L_pq", L_pq);

        for (size_t i = 0; i < std::min<size_t>(100, query_num); ++i) {
            size_t qid = i;
            index.SearchKey(query_data + i * query_dim, k, qid, search_params,
                            res + i * k, res_dists[i]);
        }

        auto search_start = std::chrono::high_resolution_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < query_num; ++i) {
            size_t qid = i;
            auto ret = index.SearchKey(query_data + i * query_dim, k, qid, search_params,
                                       res + i * k, res_dists[i]);
            cmps_vec[i] = ret.first;
            hops_vec[i] = ret.second;
        }
        auto search_end = std::chrono::high_resolution_clock::now();

        double search_seconds = std::chrono::duration<double>(search_end - search_start).count();
        float qps = static_cast<float>(query_num / search_seconds);
        float recall = ComputeRecall(query_num, k, gt_dim, res, gt_ids);

        float avg_cmps = 0.0f;
        float avg_hops = 0.0f;
        for (uint32_t i = 0; i < query_num; ++i) {
            avg_cmps += cmps_vec[i];
            avg_hops += hops_vec[i];
        }
        avg_cmps /= query_num;
        avg_hops /= query_num;
        float mean_latency_ms = static_cast<float>((search_seconds * 1000.0) / query_num);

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
    free(query_data);
    delete[] gt_ids;
    delete[] gt_dists;

    std::cout << "Search done. Evaluation: " << evaluation_save_path << std::endl;
    return 0;
}
