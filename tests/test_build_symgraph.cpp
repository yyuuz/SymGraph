#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <boost/dynamic_bitset.hpp>
#include <boost/program_options.hpp>
#include <chrono>
#include <cmath>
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

int main(int argc, char **argv) {
    std::string key_data_file;
    std::string query_data_file;
    std::string index_save_file;
    std::string data_type;
    std::string dist;
    uint32_t M_bridge;
    uint32_t M_q2k_update;
    uint32_t M_k2q_update;
    uint32_t M_pjbp, L_pjpq;
    uint32_t num_threads;
    uint32_t cold_start_size;

    po::options_description desc{"Arguments"};
    try {
        desc.add_options()("help,h", "Print information on arguments");
        desc.add_options()("data_type", po::value<std::string>(&data_type)->required(),
                           "data type <int8/uint8/float>");
        desc.add_options()("dist", po::value<std::string>(&dist)->required(),
                           "distance function <l2/ip/cosine>");
        desc.add_options()("key_data_path", po::value<std::string>(&key_data_file)->required(),
                           "Key (base) data file in bin format");
        desc.add_options()("query_data_path", po::value<std::string>(&query_data_file)->required(),
                           "Query (sampled) data file in bin format");
        desc.add_options()("index_save_path", po::value<std::string>(&index_save_file)->required(),
                           "Path for saving SYMGRAPH index");
        desc.add_options()("M_bridge", po::value<uint32_t>(&M_bridge)->default_value(100),
                           "Number of cross-modal neighbors stored in each bridge");
        desc.add_options()("M_q2k_update", po::value<uint32_t>(&M_q2k_update)->default_value(0),
                           "How many existing queries to update in q2k during each key insertion (0 means use M_bridge)");
        desc.add_options()("M_k2q_update", po::value<uint32_t>(&M_k2q_update)->default_value(0),
                           "How many existing keys to update in k2q during each query insertion (0 means use M_bridge)");
        desc.add_options()("M_pjbp", po::value<uint32_t>(&M_pjbp)->default_value(32),
                           "Number of neighbors in graph (max degree)");
        desc.add_options()("L_pjpq", po::value<uint32_t>(&L_pjpq)->default_value(500),
                           "Priority queue length for graph construction");
        desc.add_options()("cold_start_size", po::value<uint32_t>(&cold_start_size)->default_value(1000),
                           "Number of nodes for cold start phase");
        desc.add_options()("num_threads,T",
                           po::value<uint32_t>(&num_threads)->default_value(omp_get_num_procs()),
                           "Number of threads used for building index");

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

    std::cout << "Key data: " << key_data_file << std::endl;
    std::cout << "Query data: " << query_data_file << std::endl;

    uint32_t key_num, key_dim, query_num, query_dim;
    efanna2e::load_meta<float>(key_data_file.c_str(), key_num, key_dim);
    efanna2e::load_meta<float>(query_data_file.c_str(), query_num, query_dim);

    std::cout << "Key: " << key_num << " points, " << key_dim << " dim" << std::endl;
    std::cout << "Query: " << query_num << " points, " << query_dim << " dim" << std::endl;

    if (key_dim != query_dim) {
        std::cerr << "Dimension mismatch: key_dim=" << key_dim << ", query_dim=" << query_dim << std::endl;
        return -1;
    }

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

    float *key_data = nullptr;
    float *query_data = nullptr;
    efanna2e::load_data<float>(key_data_file.c_str(), key_num, key_dim, key_data);
    efanna2e::load_data<float>(query_data_file.c_str(), query_num, query_dim, query_data);

    efanna2e::Parameters parameters;
    parameters.Set<uint32_t>("M_bridge", M_bridge);
    if (M_q2k_update > 0) {
        parameters.Set<uint32_t>("M_q2k_update", M_q2k_update);
    }
    if (M_k2q_update > 0) {
        parameters.Set<uint32_t>("M_k2q_update", M_k2q_update);
    }
    parameters.Set<uint32_t>("M_pjbp", M_pjbp);
    parameters.Set<uint32_t>("L_pjpq", L_pjpq);
    parameters.Set<uint32_t>("cold_start_size", cold_start_size);
    parameters.Set<uint32_t>("num_threads", num_threads);

    std::cout << "Parameters:" << std::endl;
    std::cout << "  M_bridge: " << M_bridge << std::endl;
    std::cout << "  M_q2k_update: " << (M_q2k_update > 0 ? M_q2k_update : M_bridge) << std::endl;
    std::cout << "  M_k2q_update: " << (M_k2q_update > 0 ? M_k2q_update : M_bridge) << std::endl;
    std::cout << "  M_pjbp: " << M_pjbp << std::endl;
    std::cout << "  L_pjpq: " << L_pjpq << std::endl;
    std::cout << "  cold_start_size: " << cold_start_size << std::endl;
    std::cout << "  num_threads: " << num_threads << std::endl;

    efanna2e::IndexSymGraph index(key_dim, key_num + query_num, dist_metric);

    omp_set_num_threads(num_threads);

    auto start = std::chrono::high_resolution_clock::now();
    index.BuildSymGraph(query_num, query_data, key_num, key_data, parameters);
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> diff = end - start;
    std::cout << "Total indexing time: " << diff.count() << " seconds" << std::endl;

    index.SaveIndex(index_save_file.c_str());
    std::cout << "Index saved to " << index_save_file << std::endl;

    return 0;
}
