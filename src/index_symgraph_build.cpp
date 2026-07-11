#include "index_symgraph_common.h"

namespace efanna2e {
void IndexSymGraph::BuildSymGraph(size_t n_query, const float* query_data, size_t n_key,
                                 const float* key_data, const Parameters& parameters) {
    std::cout << "Start building SYMGRAPH index" << std::endl;
    auto build_start = std::chrono::high_resolution_clock::now();
    InvalidateSearchGraphFastPath();

    // Get parameters
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");
    uint32_t num_threads = parameters.Get<uint32_t>("num_threads");
    uint32_t cold_start_size = 1000;  // Default value
    try {
        cold_start_size = parameters.Get<uint32_t>("cold_start_size");
    } catch (...) {
        // Use default if parameter not set
    }
    if (n_key < cold_start_size || n_query < cold_start_size) {
        cold_start_size = std::min(n_key, n_query);
    }

    omp_set_num_threads(num_threads);

    // Store data pointers
    key_data_ = key_data;
    query_data_ = query_data;
    nd_ = n_key;
    nd_sq_ = n_query;

    // Normalize key data only.
    if (need_normalize) {
        std::cout << "Normalizing key data" << std::endl;
        float* mutable_key_data = const_cast<float*>(key_data_);
        for (size_t i = 0; i < n_key; ++i) {
            normalize(mutable_key_data + i * dimension_, dimension_);
        }
    }

    // Pre-allocate data structures
    key_modal_graph_.resize(n_key);
    query_modal_graph_.resize(n_query);
    key_connect_graph_.resize(n_key);
    query_connect_graph_.resize(n_query);
    q2k_bridge_.resize(n_query);
    k2q_bridge_.resize(n_key);
    key_locks_ = std::vector<std::mutex>(n_key);
    query_locks_ = std::vector<std::mutex>(n_query);
    q2k_bridge_locks_ = std::vector<std::mutex>(n_query);
    k2q_bridge_locks_ = std::vector<std::mutex>(n_key);

    for (size_t i = 0; i < n_key; ++i) {
        key_modal_graph_[i].reserve(M_pjbp * SYMGRAPH_SLACK);
        key_connect_graph_[i].reserve(M_pjbp * SYMGRAPH_SLACK * 2);
        k2q_bridge_[i].reserve(M_bridge);
    }
    for (size_t i = 0; i < n_query; ++i) {
        query_modal_graph_[i].reserve(M_pjbp * SYMGRAPH_SLACK);
        query_connect_graph_[i].reserve(M_pjbp * SYMGRAPH_SLACK * 2);
        q2k_bridge_[i].reserve(M_bridge);
    }

    num_keys_.store(0);
    num_queries_.store(0);

    std::cout << "Cold start phase with " << cold_start_size << " nodes" << std::endl;
    auto cold_start_begin = std::chrono::high_resolution_clock::now();

    // Cold start: brute-force build initial graphs and bridges
    ColdStartBuild(cold_start_size, parameters);

    auto cold_start_end = std::chrono::high_resolution_clock::now();
    auto cold_start_time =
        std::chrono::duration_cast<std::chrono::duration<double>>(cold_start_end - cold_start_begin).count();
    std::cout << "Cold start time: " << cold_start_time << " seconds" << std::endl;

    // Streaming insertion phase
    // Use proportional alternating insertion based on K:Q ratio
    std::cout << "Streaming insertion phase" << std::endl;
    auto stream_start = std::chrono::high_resolution_clock::now();

    size_t remaining_keys = n_key - cold_start_size;
    size_t remaining_queries = n_query - cold_start_size;
    size_t total_remaining = remaining_keys + remaining_queries;

    // Calculate proportional batch sizes based on K:Q ratio
    // Base batch size, scale according to ratio
    const size_t base_batch = 10000;
    size_t key_batch_size, query_batch_size;

    if (remaining_keys >= remaining_queries && remaining_queries > 0) {
        // More Keys than Queries: K batch = base, Q batch = base * (Q/K)
        double ratio = (double)remaining_queries / (double)remaining_keys;
        key_batch_size = base_batch;
        query_batch_size = std::max((size_t)1, (size_t)(base_batch * ratio));
    } else if (remaining_queries > remaining_keys && remaining_keys > 0) {
        // More Queries than Keys: Q batch = base, K batch = base * (K/Q)
        double ratio = (double)remaining_keys / (double)remaining_queries;
        query_batch_size = base_batch;
        key_batch_size = std::max((size_t)1, (size_t)(base_batch * ratio));
    } else {
        // One of them is zero
        key_batch_size = base_batch;
        query_batch_size = base_batch;
    }

    std::cout << "Proportional batch sizes - Key: " << key_batch_size
              << ", Query: " << query_batch_size
              << " (ratio K:Q = " << remaining_keys << ":" << remaining_queries << ")" << std::endl;

    size_t key_idx = cold_start_size;
    size_t query_idx = cold_start_size;
    size_t total_inserted = 0;

    while (key_idx < n_key || query_idx < n_query) {
        // Insert a batch of Keys proportionally
        size_t key_batch_end = std::min(key_idx + key_batch_size, n_key);
        size_t actual_key_batch = key_batch_end - key_idx;

        if (actual_key_batch > 0) {
            // Pre-allocate IDs sequentially to ensure ID matches data position
            uint32_t key_start_id = num_keys_.load();
            num_keys_.store(key_start_id + actual_key_batch);

#pragma omp parallel for schedule(dynamic, 64)
            for (size_t i = 0; i < actual_key_batch; ++i) {
                uint32_t k_id = key_start_id + i;
                AddKeyWithId(key_data_ + k_id * dimension_, k_id, parameters);
            }
            key_idx = key_batch_end;
            total_inserted += actual_key_batch;
        }

        // Insert a batch of Queries proportionally
        size_t query_batch_end = std::min(query_idx + query_batch_size, n_query);
        size_t actual_query_batch = query_batch_end - query_idx;

        if (actual_query_batch > 0) {
            // Pre-allocate IDs sequentially to ensure ID matches data position
            uint32_t query_start_id = num_queries_.load();
            num_queries_.store(query_start_id + actual_query_batch);

#pragma omp parallel for schedule(dynamic, 64)
            for (size_t i = 0; i < actual_query_batch; ++i) {
                uint32_t q_id = query_start_id + i;
                AddQueryWithId(query_data_ + q_id * dimension_, q_id, parameters);
            }
            query_idx = query_batch_end;
            total_inserted += actual_query_batch;
        }

        // Progress output every 1000 iterations
        if (total_inserted % 1000 == 0) {
            std::cout << "\r" << std::fixed << std::setprecision(1)
                      << (100.0 * total_inserted) / total_remaining
                      << "% streaming insertion (K: " << key_idx << "/" << n_key
                      << ", Q: " << query_idx << "/" << n_query << ")" << std::endl;
        }
    }
    std::cout << std::endl;

    auto stream_end = std::chrono::high_resolution_clock::now();
    auto stream_time =
        std::chrono::duration_cast<std::chrono::duration<double>>(stream_end - stream_start).count();
    std::cout << "\nStreaming insertion time: " << stream_time << " seconds" << std::endl;

    // Output detailed time breakdown
    double total_accounted = time_cross_modal_search_.load() + time_bridge_maintenance_.load() +
                             time_phase1_build_.load() + time_same_modal_search_.load() +
                             time_phase2_build_.load();

    std::cout << "\n=== Streaming Insertion Time Breakdown ===" << std::endl;
    std::cout << "Cross-modal search:  " << std::fixed << std::setprecision(2)
              << time_cross_modal_search_.load() << "s ("
              << (time_cross_modal_search_.load()/total_accounted*100) << "%)" << std::endl;
    std::cout << "Bridge maintenance:  " << time_bridge_maintenance_.load() << "s ("
              << (time_bridge_maintenance_.load()/total_accounted*100) << "%)" << std::endl;
    std::cout << "Phase1 build:        " << time_phase1_build_.load() << "s ("
              << (time_phase1_build_.load()/total_accounted*100) << "%)" << std::endl;
    std::cout << "Same-modal search:   " << time_same_modal_search_.load() << "s ("
              << (time_same_modal_search_.load()/total_accounted*100) << "%)" << std::endl;
    std::cout << "Phase2 build:        " << time_phase2_build_.load() << "s ("
              << (time_phase2_build_.load()/total_accounted*100) << "%)" << std::endl;
    std::cout << "Total accounted:     " << total_accounted << "s" << std::endl;
    std::cout << "Other overhead:      " << (stream_time - total_accounted) << "s" << std::endl;
    std::cout << "==========================================\n" << std::endl;

    // Recalculate entry points
    CalculateKeyEp();
    CalculateQueryEp();
    BuildSearchGraphFastPath();

    auto build_end = std::chrono::high_resolution_clock::now();
    auto total_time =
        std::chrono::duration_cast<std::chrono::duration<double>>(build_end - build_start).count();
    std::cout << "Total build time: " << total_time << " seconds" << std::endl;

    // Statistics
    float key_avg_degree = 0, query_avg_degree = 0;
    uint32_t key_max_degree = 0, query_max_degree = 0;
    for (size_t i = 0; i < n_key; ++i) {
        auto total_deg =
            static_cast<uint32_t>(key_modal_graph_[i].size() + key_connect_graph_[i].size());
        key_avg_degree += total_deg;
        key_max_degree = std::max(key_max_degree, total_deg);
    }
    for (size_t i = 0; i < n_query; ++i) {
        auto total_deg =
            static_cast<uint32_t>(query_modal_graph_[i].size() + query_connect_graph_[i].size());
        query_avg_degree += total_deg;
        query_max_degree = std::max(query_max_degree, total_deg);
    }
    std::cout << "Key graph avg degree: " << key_avg_degree / n_key << ", max: " << key_max_degree << std::endl;
    std::cout << "Query graph avg degree: " << query_avg_degree / n_query << ", max: " << query_max_degree
              << std::endl;
}

void IndexSymGraph::ColdStartBuild(size_t cold_start_size, const Parameters& parameters) {
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");

    // Brute-force build initial bridges
    std::cout << "Building initial bridges..." << std::endl;

#pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < cold_start_size; ++i) {
        // q2k_bridge_[i]: Query i's nearest M_bridge Keys with distances
        std::vector<std::pair<float, uint32_t>> dists;
        dists.reserve(cold_start_size);
        for (size_t j = 0; j < cold_start_size; ++j) {
            float d = distance_->compare(query_data_ + i * dimension_, key_data_ + j * dimension_,
                                         (unsigned)dimension_);
            dists.push_back({d, (uint32_t)j});
        }
        std::partial_sort(dists.begin(), dists.begin() + std::min((size_t)M_bridge, dists.size()),
                          dists.end());
        for (size_t j = 0; j < std::min((size_t)M_bridge, dists.size()); ++j) {
            q2k_bridge_[i].push_back(dists[j]);  // Store (distance, id) pair
        }
    }

#pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < cold_start_size; ++i) {
        // k2q_bridge_[i]: Key i's nearest M_bridge Queries with distances
        std::vector<std::pair<float, uint32_t>> dists;
        dists.reserve(cold_start_size);
        for (size_t j = 0; j < cold_start_size; ++j) {
            float d = distance_->compare(key_data_ + i * dimension_, query_data_ + j * dimension_,
                                         (unsigned)dimension_);
            dists.push_back({d, (uint32_t)j});
        }
        std::partial_sort(dists.begin(), dists.begin() + std::min((size_t)M_bridge, dists.size()),
                          dists.end());
        for (size_t j = 0; j < std::min((size_t)M_bridge, dists.size()); ++j) {
            k2q_bridge_[i].push_back(dists[j]);  // Store (distance, id) pair
        }
    }

    // Build the initial key modal graph via cross-modal anchor projection.
    // For each key k, find its nearest query q, then use q's key neighbors as candidates
    std::cout << "Building initial key graph (cross-modal)..." << std::endl;

#pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < cold_start_size; ++i) {
        // k2q_bridge_[i][0] is the nearest query to key i (bridge is sorted by distance)
        if (k2q_bridge_[i].empty()) continue;
        uint32_t nearest_q = k2q_bridge_[i][0].second;  // Extract query id from pair

        // Get cross-modal candidates from q2k_bridge_[nearest_q]
        std::vector<Neighbor> candidates;
        candidates.reserve(M_bridge);
        for (const auto& [dist, k] : q2k_bridge_[nearest_q]) {  // Extract key id from pair
            if (k != i && k < cold_start_size) {
                float d = distance_->compare(key_data_ + i * dimension_, key_data_ + k * dimension_, dimension_);
                candidates.emplace_back(k, d, false);
            }
        }

        std::vector<uint32_t> pruned;
        if (!candidates.empty()) {
            PruneCandidates(candidates, key_data_ + i * dimension_, i, key_data_, parameters, pruned);
        }
        key_modal_graph_[i] = pruned;
    }

    // Add reverse edges for key_modal_graph_
    std::cout << "Adding reverse edges for key graph..." << std::endl;
    for (size_t i = 0; i < cold_start_size; ++i) {
        KeyGraphAddReverse(i, parameters);
    }

    // Build initial query_modal_graph_ via cross-modal neighbors
    // For each query q, find its nearest key k, then use k's query neighbors as candidates
    std::cout << "Building initial query graph (cross-modal)..." << std::endl;

#pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < cold_start_size; ++i) {
        // q2k_bridge_[i][0] is the nearest key to query i (bridge is sorted by distance)
        if (q2k_bridge_[i].empty()) continue;
        uint32_t nearest_k = q2k_bridge_[i][0].second;  // Extract key id from pair

        // Get cross-modal candidates from k2q_bridge_[nearest_k]
        std::vector<Neighbor> candidates;
        candidates.reserve(M_bridge);
        for (const auto& [dist, q] : k2q_bridge_[nearest_k]) {  // Extract query id from pair
            if (q != i && q < cold_start_size) {
                float d = distance_->compare(query_data_ + i * dimension_, query_data_ + q * dimension_, dimension_);
                candidates.emplace_back(q, d, false);
            }
        }

        std::vector<uint32_t> pruned;
        if (!candidates.empty()) {
            PruneCandidates(candidates, query_data_ + i * dimension_, i, query_data_, parameters, pruned);
        }
        query_modal_graph_[i] = pruned;
    }

    // Add reverse edges for query graph
    std::cout << "Adding reverse edges for query graph..." << std::endl;
    for (size_t i = 0; i < cold_start_size; ++i) {
        QueryGraphAddReverse(i, parameters);
    }

    num_keys_.store(cold_start_size);
    num_queries_.store(cold_start_size);

    // Calculate entry points
    CalculateKeyEp();
    CalculateQueryEp();

    std::cout << "Cold start completed. Key EP: " << key_ep_ << ", Query EP: " << query_ep_ << std::endl;
}


}  // namespace efanna2e
