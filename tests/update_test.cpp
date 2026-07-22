#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <boost/program_options.hpp>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include "efanna2e/distance.h"
#include "efanna2e/parameters.h"
#include "efanna2e/util.h"
#include "index_symgraph.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;

namespace {

constexpr const char* kDefaultIndexPath = "../data/clip-webvid-2.5M/symgraph_webvid_2.5M_compacted.index";
constexpr const char* kDefaultBaseData =
    "../data/clip-webvid-2.5M/base.2.5M.fbin";
constexpr const char* kDefaultQueryData =
    "../data/clip-webvid-2.5M/query.train.2.5M.fbin";
constexpr const char* kDefaultNewKeyData =
    "../data/streamtest/webvid/Kstream.fbin";
constexpr const char* kDefaultOutputIndex = "../data/clip-webvid-2.5M/symgraph_webvid_2.5M_updated.index";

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

void EnsureParentDir(const std::string& path) {
    fs::path output_path(path);
    if (output_path.has_parent_path()) {
        fs::create_directories(output_path.parent_path());
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string index_path = kDefaultIndexPath;
    std::string base_data_path = kDefaultBaseData;
    std::string query_data_path = kDefaultQueryData;
    std::string new_key_data_path = kDefaultNewKeyData;
    std::string output_index_path = kDefaultOutputIndex;
    std::string data_type = "float";
    std::string dist = "cosine";
    uint32_t M_bridge = 100;
    uint32_t M_q2k_update = 0;
    uint32_t M = 35;
    uint32_t L = 500;
    uint32_t num_threads = 64;
    uint32_t batch_size = 25000;
    uint32_t max_insert = 0;

    po::options_description desc{"Arguments"};
    try {
        desc.add_options()("help,h", "Print information on arguments");
        desc.add_options()("data_type", po::value<std::string>(&data_type)->default_value(data_type),
                           "data type <float>");
        desc.add_options()("dist", po::value<std::string>(&dist)->default_value(dist),
                           "distance function <l2/ip/cosine>");
        desc.add_options()("index_path", po::value<std::string>(&index_path)->default_value(index_path),
                           "Input full SymGraph index");
        desc.add_options()("base_data_path", po::value<std::string>(&base_data_path)->default_value(base_data_path),
                           "Existing key vectors in fbin format");
        desc.add_options()("query_data_path", po::value<std::string>(&query_data_path)->default_value(query_data_path),
                           "Training query vectors used by the loaded index");
        desc.add_options()("new_key_data_path",
                           po::value<std::string>(&new_key_data_path)->default_value(new_key_data_path),
                           "New key vectors to insert in fbin format");
        desc.add_options()("output_index_path",
                           po::value<std::string>(&output_index_path)->default_value(output_index_path),
                           "Output full SymGraph index after insertion");
        desc.add_options()("M_bridge", po::value<uint32_t>(&M_bridge)->default_value(M_bridge),
                           "Number of cross-modal neighbors stored in each bridge");
        desc.add_options()("M_q2k_update", po::value<uint32_t>(&M_q2k_update)->default_value(M_q2k_update),
                           "How many existing queries to update in q2k during each key insertion");
        desc.add_options()("M", po::value<uint32_t>(&M)->default_value(M),
                           "Degree bound for auxiliary and navigation neighbor lists");
        desc.add_options()("L", po::value<uint32_t>(&L)->default_value(L),
                           "Beam width for insertion-time graph searches");
        desc.add_options()("batch_size", po::value<uint32_t>(&batch_size)->default_value(batch_size),
                           "Number of new keys inserted per parallel batch");
        desc.add_options()("max_insert", po::value<uint32_t>(&max_insert)->default_value(max_insert),
                           "Maximum number of new keys to insert; 0 means all new keys");
        desc.add_options()("num_threads,T", po::value<uint32_t>(&num_threads)->default_value(num_threads),
                           "Number of insertion threads");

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
    if (num_threads == 0 || batch_size == 0) {
        std::cerr << "num_threads and batch_size must be positive" << std::endl;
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

    uint32_t base_num, base_dim;
    uint32_t query_num, query_dim;
    uint32_t new_key_file_num, new_key_dim;
    efanna2e::load_meta<float>(base_data_path.c_str(), base_num, base_dim);
    efanna2e::load_meta<float>(query_data_path.c_str(), query_num, query_dim);
    efanna2e::load_meta<float>(new_key_data_path.c_str(), new_key_file_num, new_key_dim);

    if (base_dim != query_dim || base_dim != new_key_dim) {
        std::cerr << "Dimension mismatch: base_dim=" << base_dim
                  << ", query_dim=" << query_dim
                  << ", new_key_dim=" << new_key_dim << std::endl;
        return -1;
    }

    efanna2e::IndexSymGraph index(base_dim, static_cast<size_t>(base_num) + new_key_file_num + query_num,
                                  dist_metric);
    std::cout << "Loading full index: " << index_path << std::endl;
    index.LoadIndex(index_path.c_str());

    uint32_t old_key_count = index.GetNumKeys();
    uint32_t loaded_query_count = index.GetNumQueries();
    if (base_num < old_key_count) {
        std::cerr << "Base data has fewer vectors than the loaded index: base_num=" << base_num
                  << ", index_keys=" << old_key_count << std::endl;
        return -1;
    }
    if (query_num < loaded_query_count) {
        std::cerr << "Query data has fewer vectors than the loaded index: query_num=" << query_num
                  << ", index_queries=" << loaded_query_count << std::endl;
        return -1;
    }

    uint32_t insert_key_count = new_key_file_num;
    if (max_insert > 0) {
        insert_key_count = std::min(new_key_file_num, max_insert);
    }
    uint32_t total_keys = old_key_count + insert_key_count;

    std::cout << "Existing keys: " << old_key_count
              << ", loaded queries: " << loaded_query_count
              << ", new keys to insert: " << insert_key_count
              << ", total keys after update: " << total_keys << std::endl;
    std::cout << "Insertion parameters: M_bridge=" << M_bridge
              << ", M_q2k_update=" << (M_q2k_update > 0 ? M_q2k_update : M_bridge)
              << ", M=" << M
              << ", L=" << L
              << ", batch_size=" << batch_size
              << ", num_threads=" << num_threads << std::endl;

    float* base_data = nullptr;
    float* query_data = nullptr;
    float* new_key_data = nullptr;
    efanna2e::load_data<float>(base_data_path.c_str(), base_num, base_dim, base_data);
    efanna2e::load_data<float>(query_data_path.c_str(), query_num, query_dim, query_data);
    efanna2e::load_data<float>(new_key_data_path.c_str(), new_key_file_num, new_key_dim, new_key_data);

    float* full_key_data = static_cast<float*>(
        memalign(32, static_cast<size_t>(total_keys) * base_dim * sizeof(float)));
    if (full_key_data == nullptr) {
        std::cerr << "Failed to allocate full key data buffer" << std::endl;
        free(base_data);
        free(query_data);
        free(new_key_data);
        return -1;
    }
    std::memcpy(full_key_data, base_data, static_cast<size_t>(old_key_count) * base_dim * sizeof(float));
    std::memcpy(full_key_data + static_cast<size_t>(old_key_count) * base_dim,
                new_key_data, static_cast<size_t>(insert_key_count) * base_dim * sizeof(float));

    efanna2e::Parameters params;
    params.Set<uint32_t>("M_bridge", M_bridge);
    if (M_q2k_update > 0) {
        params.Set<uint32_t>("M_q2k_update", M_q2k_update);
    }
    params.Set<uint32_t>("M", M);
    params.Set<uint32_t>("L", L);
    params.Set<uint32_t>("num_threads", num_threads);

    index.SetKeyData(full_key_data, old_key_count);
    index.SetQueryData(query_data, loaded_query_count);
    index.ReserveKeyCapacity(total_keys, params);

    uint32_t current_key_count = old_key_count;
    double total_insert_seconds = 0.0;
    while (current_key_count < total_keys) {
        uint32_t chunk = std::min(batch_size, total_keys - current_key_count);
        uint32_t batch_begin = current_key_count;

        omp_set_num_threads(num_threads);
        index.SetKeyData(full_key_data, current_key_count + chunk);
        auto insert_start = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 64)
        for (uint32_t i = 0; i < chunk; ++i) {
            uint32_t kid = batch_begin + i;
            index.AddKeyWithId(full_key_data + static_cast<size_t>(kid) * base_dim, kid, params);
        }
        auto insert_end = std::chrono::steady_clock::now();

        double batch_seconds = std::chrono::duration<double>(insert_end - insert_start).count();
        total_insert_seconds += batch_seconds;
        current_key_count += chunk;
        std::cout << "[InsertBatch] keys=[" << batch_begin << ", " << current_key_count << ")"
                  << " chunk=" << chunk
                  << " seconds=" << batch_seconds
                  << " inserted=" << (current_key_count - old_key_count) << "/" << insert_key_count
                  << std::endl;
    }

    EnsureParentDir(output_index_path);
    index.SaveIndex(output_index_path.c_str());

    std::cout << "Update complete. Inserted " << insert_key_count
              << " keys in " << total_insert_seconds << " seconds. Saved to "
              << output_index_path << std::endl;

    free(base_data);
    free(query_data);
    free(new_key_data);
    free(full_key_data);
    return 0;
}
