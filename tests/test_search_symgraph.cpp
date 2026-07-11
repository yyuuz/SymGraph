#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <boost/dynamic_bitset.hpp>
#include <boost/program_options.hpp>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "efanna2e/distance.h"
#include "efanna2e/neighbor.h"
#include "efanna2e/parameters.h"
#include "efanna2e/util.h"
#include "index_symgraph.h"

namespace po = boost::program_options;

float ComputeRecall(uint32_t q_num, uint32_t k, uint32_t gt_dim, uint32_t *res, uint32_t *gt) {
    uint32_t total_count = 0;
    for (uint32_t i = 0; i < q_num; i++) {
        std::vector<uint32_t> one_gt(gt + i * gt_dim, gt + i * gt_dim + k);
        std::vector<uint32_t> intersection;
        std::vector<uint32_t> temp_res(res + i * k, res + i * k + k);
        for (auto p : one_gt) {
            if (std::find(temp_res.begin(), temp_res.end(), p) != temp_res.end()) {
                intersection.push_back(p);
            }
        }
        total_count += static_cast<uint32_t>(intersection.size());
    }
    return static_cast<float>(total_count) / (float)(k * q_num);
}

int main(int argc, char **argv) {
    std::string key_data_file;
    std::string query_file;
    std::string gt_file;
    std::string index_file;
    std::string data_type;
    std::string dist;
    std::vector<uint32_t> L_vec;
    uint32_t num_threads;
    uint32_t k;
    uint32_t search_prefetch_len = 6;
    uint32_t search_entry_prefetch_lines = 4;
    uint32_t search_current_graph_prefetch_lines = 2;
    uint32_t search_vector_prefetch_lines = 2;
    uint32_t search_graph_prefetch_lines = 2;
    uint32_t search_next_vector_prefetch_lines = 0;
    std::string evaluation_save_path = "";
    bool use_projection = false;

    po::options_description desc{"Arguments"};
    try {
        desc.add_options()("help,h", "Print information on arguments");
        desc.add_options()("data_type", po::value<std::string>(&data_type)->required(),
                           "data type <int8/uint8/float>");
        desc.add_options()("dist", po::value<std::string>(&dist)->required(),
                           "distance function <l2/ip/cosine>");
        desc.add_options()("key_data_path", po::value<std::string>(&key_data_file)->required(),
                           "Key (base) data file in bin format");
        desc.add_options()("query_path", po::value<std::string>(&query_file)->required(),
                           "Query file in bin format");
        desc.add_options()("gt_path", po::value<std::string>(&gt_file)->required(),
                           "Groundtruth file in bin format");
        desc.add_options()("index_path", po::value<std::string>(&index_file)->required(),
                           "SYMGRAPH index file path");
        desc.add_options()("L_pq", po::value<std::vector<uint32_t>>(&L_vec)->multitoken()->required(),
                           "Priority queue length for searching");
        desc.add_options()("k", po::value<uint32_t>(&k)->default_value(10)->required(),
                           "k nearest neighbors");
        desc.add_options()("evaluation_save_path", po::value<std::string>(&evaluation_save_path),
                           "Path for saving evaluation results");
        desc.add_options()("num_threads,T",
                           po::value<uint32_t>(&num_threads)->default_value(omp_get_num_procs()),
                           "Number of threads used for searching");
        desc.add_options()("search_prefetch_len",
                           po::value<uint32_t>(&search_prefetch_len)->default_value(6),
                           "Rolling prefetch window length for future candidate vectors");
        desc.add_options()("search_entry_prefetch_lines",
                           po::value<uint32_t>(&search_entry_prefetch_lines)->default_value(4),
                           "Number of T0 cache lines to prefetch for the entry point vector");
        desc.add_options()("search_current_graph_prefetch_lines",
                           po::value<uint32_t>(&search_current_graph_prefetch_lines)->default_value(2),
                           "Number of T0 cache lines to prefetch for the current adjacency list");
        desc.add_options()("search_vector_prefetch_lines",
                           po::value<uint32_t>(&search_vector_prefetch_lines)->default_value(2),
                           "Number of T1 cache lines to prefetch for future candidate vectors");
        desc.add_options()("search_graph_prefetch_lines",
                           po::value<uint32_t>(&search_graph_prefetch_lines)->default_value(2),
                           "Number of T1 cache lines to prefetch for the next frontier adjacency list");
        desc.add_options()("search_next_vector_prefetch_lines",
                           po::value<uint32_t>(&search_next_vector_prefetch_lines)->default_value(0),
                           "Number of T1 cache lines to prefetch for the next frontier vector");
        desc.add_options()("projection", po::bool_switch(&use_projection),
                           "Load projection graph only (search-only index)");

        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc;
            return 0;
        }
        po::notify(vm);
    } catch (const std::exception &ex) {
        std::cerr << ex.what() << '\n';
        return -1;
    }

    uint32_t key_num, key_dim;
    efanna2e::load_meta<float>(key_data_file.c_str(), key_num, key_dim);

    efanna2e::Metric dist_metric = efanna2e::INNER_PRODUCT;
    if (dist == "l2") {
        dist_metric = efanna2e::L2;
        std::cout << "Using L2 as distance metric" << std::endl;
    } else if (dist == "ip") {
        dist_metric = efanna2e::INNER_PRODUCT;
        std::cout << "Using inner product as distance metric" << std::endl;
    } else if (dist == "cosine") {
        dist_metric = efanna2e::COSINE;
        std::cout << "Using cosine as distance metric" << std::endl;
    } else {
        std::cout << "Unknown distance type: " << dist << std::endl;
        return -1;
    }

    efanna2e::Parameters parameters;
    parameters.Set<uint32_t>("num_threads", num_threads);
    parameters.Set<uint32_t>("search_prefetch_len", search_prefetch_len);
    parameters.Set<uint32_t>("search_entry_prefetch_lines", search_entry_prefetch_lines);
    parameters.Set<uint32_t>("search_current_graph_prefetch_lines", search_current_graph_prefetch_lines);
    parameters.Set<uint32_t>("search_vector_prefetch_lines", search_vector_prefetch_lines);
    parameters.Set<uint32_t>("search_graph_prefetch_lines", search_graph_prefetch_lines);
    parameters.Set<uint32_t>("search_next_vector_prefetch_lines", search_next_vector_prefetch_lines);
    omp_set_num_threads(num_threads);

    // Load query data
    uint32_t q_pts, q_dim;
    efanna2e::load_meta<float>(query_file.c_str(), q_pts, q_dim);
    float *query_data = nullptr;
    efanna2e::load_data<float>(query_file.c_str(), q_pts, q_dim, query_data);
    float *aligned_query_data = efanna2e::data_align(query_data, q_pts, q_dim);

    // Load ground truth
    uint32_t gt_pts, gt_dim;
    uint32_t *gt_ids = nullptr;
    float *gt_dists = nullptr;
    efanna2e::load_gt_meta<uint32_t>(gt_file.c_str(), gt_pts, gt_dim);
    efanna2e::load_gt_data_with_dist<uint32_t, float>(gt_file.c_str(), gt_pts, gt_dim, gt_ids, gt_dists);

    if (!std::filesystem::exists(index_file.c_str())) {
        std::cout << "Index file does not exist: " << index_file << std::endl;
        return -1;
    }

    efanna2e::IndexSymGraph index(q_dim, key_num, dist_metric);

    // Load index
    std::cout << "Loading index: " << index_file << std::endl;
    if (use_projection) {
        index.LoadProjectionGraph(index_file.c_str());
    } else {
        index.LoadIndex(index_file.c_str());
    }

    // Load key data
    index.LoadKeyData(key_data_file.c_str());

    if (index.need_normalize) {
        std::cout << "Normalizing query data" << std::endl;
        for (uint32_t i = 0; i < q_pts; i++) {
            efanna2e::normalize<float>(aligned_query_data + i * q_dim, q_dim);
        }
    }

    index.InitVisitedListPool(num_threads);

    // Search
    std::cout << "k: " << k << std::endl;
    uint32_t *res = new uint32_t[q_pts * k];
    memset(res, 0, sizeof(uint32_t) * q_pts * k);
    std::vector<std::vector<float>> res_dists(q_pts, std::vector<float>(k, 0.0));
    uint32_t *cmps_vec = (uint32_t *)aligned_alloc(4, sizeof(uint32_t) * q_pts);
    memset(cmps_vec, 0, sizeof(uint32_t) * q_pts);
    uint32_t *hops_vec = (uint32_t *)aligned_alloc(4, sizeof(uint32_t) * q_pts);
    memset(hops_vec, 0, sizeof(uint32_t) * q_pts);

    std::ofstream evaluation_out;
    if (!evaluation_save_path.empty()) {
        evaluation_out.open(evaluation_save_path, std::ios::out);
        evaluation_out << "L_pq,QPS,avg_cmps,mean_latency_ms,recall@" << k << ",avg_hops" << std::endl;
    }

    std::cout << "Using threads: " << num_threads << std::endl;
    std::cout << "L_pq\t\tQPS\t\t\tavg_cmps\tmean_latency\trecall@" << k << "\tavg_hops" << std::endl;

    for (uint32_t L_pq : L_vec) {
        if (k > L_pq) {
            std::cout << "L_pq must be >= k" << std::endl;
            continue;
        }
        parameters.Set<uint32_t>("L_pq", L_pq);

        // Warm up
        for (size_t i = 0; i < std::min((size_t)100, (size_t)q_pts); ++i) {
            index.SearchKey(aligned_query_data + i * q_dim, k, i, parameters, res + i * k, res_dists[i]);
        }

        // Timed search
        auto start = std::chrono::high_resolution_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < q_pts; ++i) {
            auto ret_val =
                index.SearchKey(aligned_query_data + i * q_dim, k, i, parameters, res + i * k, res_dists[i]);
            cmps_vec[i] = ret_val.first;
            hops_vec[i] = ret_val.second;
        }
        auto end = std::chrono::high_resolution_clock::now();

        auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        float qps = (float)q_pts / ((float)diff / 1000.0);
        float recall = ComputeRecall(q_pts, k, gt_dim, res, gt_ids);

        float avg_cmps = 0.0;
        for (size_t i = 0; i < q_pts; ++i) {
            avg_cmps += cmps_vec[i];
        }
        avg_cmps /= q_pts;

        float avg_hops = 0.0;
        for (size_t i = 0; i < q_pts; ++i) {
            avg_hops += hops_vec[i];
        }
        avg_hops /= (float)q_pts;

        std::cout << L_pq << "\t\t" << qps << "\t\t" << avg_cmps << "\t\t" << ((float)diff / q_pts) << "\t\t"
                  << recall << "\t\t" << avg_hops << std::endl;

        if (evaluation_out.is_open()) {
            evaluation_out << L_pq << "," << qps << "," << avg_cmps << "," << ((float)diff / q_pts) << ","
                           << recall << "," << avg_hops << std::endl;
        }
    }

    if (evaluation_out.is_open()) {
        evaluation_out.close();
    }

    delete[] res;
    free(cmps_vec);
    free(hops_vec);
    delete[] aligned_query_data;
    delete[] gt_ids;

    return 0;
}
