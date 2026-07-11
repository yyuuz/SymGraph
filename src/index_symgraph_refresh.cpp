#include "index_symgraph_common.h"

namespace efanna2e {

void IndexSymGraph::RefreshAllBridges(const Parameters& parameters) {
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");
    uint32_t n_keys = num_keys_.load();
    uint32_t n_queries = num_queries_.load();

    std::cout << "Refreshing all bridges..." << std::endl;
    std::cout << "  Keys: " << n_keys << ", Queries: " << n_queries << ", M_bridge: " << M_bridge << std::endl;

    // Ensure bridge arrays are properly sized
    if (k2q_bridge_.size() < n_keys) {
        k2q_bridge_.resize(n_keys);
        k2q_bridge_locks_ = std::vector<std::mutex>(n_keys);
    }
    if (q2k_bridge_.size() < n_queries) {
        q2k_bridge_.resize(n_queries);
        q2k_bridge_locks_ = std::vector<std::mutex>(n_queries);
    }

    auto start = std::chrono::high_resolution_clock::now();

    // Refresh k2q_bridge: for each key, search query graph to find top M_bridge queries
    std::cout << "  Refreshing k2q_bridge..." << std::endl;
#pragma omp parallel for schedule(dynamic, 64)
    for (uint32_t k = 0; k < n_keys; ++k) {
        std::vector<std::pair<float, uint32_t>> results;
        SearchQueryGraph(key_data_ + k * dimension_, M_bridge, parameters, results);

        std::lock_guard<std::mutex> guard(k2q_bridge_locks_[k]);
        k2q_bridge_[k].clear();
        for (auto& [dist, qid] : results) {
            k2q_bridge_[k].push_back({dist, qid});
        }
    }

    // Refresh q2k_bridge: for each query, search key graph to find top M_bridge keys
    std::cout << "  Refreshing q2k_bridge..." << std::endl;
#pragma omp parallel for schedule(dynamic, 64)
    for (uint32_t q = 0; q < n_queries; ++q) {
        std::vector<std::pair<float, uint32_t>> results;
        SearchKeyGraph(query_data_ + q * dimension_, M_bridge, parameters, results);

        std::lock_guard<std::mutex> guard(q2k_bridge_locks_[q]);
        q2k_bridge_[q].clear();
        for (auto& [dist, kid] : results) {
            q2k_bridge_[q].push_back({dist, kid});
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
    std::cout << "  Bridge refresh completed in " << duration << " seconds" << std::endl;
}

void IndexSymGraph::RefreshKeyGraph(const Parameters& parameters) {
    InvalidateSearchGraphFastPath();
    uint32_t n_keys = num_keys_.load();
    uint32_t n_queries = num_queries_.load();
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");
    uint32_t L_pjpq = parameters.Get<uint32_t>("L_pjpq");

    if (n_keys == 0 || n_queries == 0) {
        std::cout << "  [Key] Skip refresh due to empty data" << std::endl;
        return;
    }

    std::cout << "  [Key] Phase 1: refreshing modal neighbors from bridge anchors" << std::endl;

#pragma omp parallel for schedule(dynamic, 2048)
    for (uint32_t k = 0; k < n_keys; ++k) {
        std::lock_guard<std::mutex> guard(key_locks_[k]);
        key_modal_graph_[k].clear();
        key_connect_graph_[k].clear();
    }

#pragma omp parallel for schedule(dynamic, 128)
    for (uint32_t q = 0; q < n_queries; ++q) {
        std::vector<std::pair<float, uint32_t>> q2k_copy;
        {
            std::lock_guard<std::mutex> guard(q2k_bridge_locks_[q]);
            q2k_copy = q2k_bridge_[q];
        }
        if (q2k_copy.empty()) continue;

        if (q2k_copy.size() > M_bridge) {
            q2k_copy.resize(M_bridge);
        }

        uint32_t cur_tgt = q2k_copy[0].second;
        if (cur_tgt >= n_keys) continue;

        std::vector<uint32_t> candidates;
        candidates.reserve(q2k_copy.size());
        for (size_t idx = 1; idx < q2k_copy.size(); ++idx) {
            uint32_t nbr = q2k_copy[idx].second;
            if (nbr == cur_tgt || nbr >= n_keys) continue;
            candidates.push_back(nbr);
        }

        std::vector<uint32_t> pruned;
        if (!candidates.empty()) {
            PruneCandidatesCrossModal(candidates, cur_tgt, key_data_, query_data_, k2q_bridge_, parameters,
                                      pruned);
        }

        {
            std::lock_guard<std::mutex> guard(key_locks_[cur_tgt]);
            key_modal_graph_[cur_tgt] = pruned;
        }
    }

    std::cout << "  [Key] Adding reverse links for Phase 1" << std::endl;
#pragma omp parallel for schedule(dynamic, 256)
    for (uint32_t k = 0; k < n_keys; ++k) {
        KeyGraphAddReverse(k, parameters);
    }

    std::cout << "  [Key] Enforcing degree cap after Phase 1" << std::endl;
#pragma omp parallel for schedule(dynamic, 256)
    for (uint32_t k = 0; k < n_keys; ++k) {
        std::vector<uint32_t> nbr_copy;
        {
            std::lock_guard<std::mutex> guard(key_locks_[k]);
            nbr_copy = key_modal_graph_[k];
        }
        if (nbr_copy.size() <= M_pjbp) continue;

        std::vector<Neighbor> candidates;
        candidates.reserve(nbr_copy.size());
        for (auto nbr : nbr_copy) {
            if (nbr >= n_keys) continue;
            float d = distance_->compare(key_data_ + k * dimension_, key_data_ + nbr * dimension_, dimension_);
            candidates.emplace_back(nbr, d, false);
        }

        std::vector<uint32_t> pruned;
        PruneCandidates(candidates, key_data_ + k * dimension_, k, key_data_, parameters, pruned);

        {
            std::lock_guard<std::mutex> guard(key_locks_[k]);
            key_modal_graph_[k] = pruned;
        }
    }

    std::cout << "  [Key] Phase 2: connectivity enhancement" << std::endl;
    std::vector<std::vector<uint32_t>> new_connect(n_keys);

#pragma omp parallel for schedule(dynamic, 128)
    for (uint32_t k = 0; k < n_keys; ++k) {
        boost::dynamic_bitset<> visited(n_keys, false);
        std::vector<Neighbor> search_retset;
        search_retset.reserve(L_pjpq);
        NeighborPriorityQueue search_pool;
        SearchKeyGraphInternal(search_pool, key_data_ + k * dimension_, k, parameters, visited, search_retset);

        std::vector<Neighbor> filtered;
        filtered.reserve(search_retset.size());
        for (auto& n : search_retset) {
            if (n.id == k) continue;
            filtered.push_back(n);
        }

        std::vector<uint32_t> pruned;
        if (!filtered.empty()) {
            PruneSearchCandidates(filtered, key_data_ + k * dimension_, k, key_data_,
                                  key_modal_graph_, key_connect_graph_, key_locks_, parameters, pruned);
        }
        new_connect[k] = std::move(pruned);
    }

#pragma omp parallel for schedule(dynamic, 128)
    for (uint32_t k = 0; k < n_keys; ++k) {
        std::vector<uint32_t> filtered;
        filtered.reserve(M_pjbp);

        std::vector<uint32_t> modal_copy;
        {
            std::lock_guard<std::mutex> guard(key_locks_[k]);
            modal_copy = key_modal_graph_[k];
        }

        for (auto nbr : new_connect[k]) {
            if (nbr >= n_keys) continue;
            if (std::find(modal_copy.begin(), modal_copy.end(), nbr) != modal_copy.end()) continue;
            if (std::find(filtered.begin(), filtered.end(), nbr) != filtered.end()) continue;
            filtered.push_back(nbr);
            if (filtered.size() >= M_pjbp) break;
        }

        {
            std::lock_guard<std::mutex> guard(key_locks_[k]);
            key_connect_graph_[k] = filtered;
        }
        KeySupplyAddReverse(k, parameters);
    }
    BuildSearchGraphFastPath();
}

void IndexSymGraph::RefreshQueryGraph(const Parameters& parameters) {
    uint32_t n_keys = num_keys_.load();
    uint32_t n_queries = num_queries_.load();
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");
    uint32_t L_pjpq = parameters.Get<uint32_t>("L_pjpq");

    if (n_keys == 0 || n_queries == 0) {
        std::cout << "  [Query] Skip refresh due to empty data" << std::endl;
        return;
    }

    std::cout << "  [Query] Phase 1: refreshing modal neighbors from bridge anchors" << std::endl;

#pragma omp parallel for schedule(dynamic, 2048)
    for (uint32_t q = 0; q < n_queries; ++q) {
        std::lock_guard<std::mutex> guard(query_locks_[q]);
        query_modal_graph_[q].clear();
        query_connect_graph_[q].clear();
    }

#pragma omp parallel for schedule(dynamic, 128)
    for (uint32_t k = 0; k < n_keys; ++k) {
        std::vector<std::pair<float, uint32_t>> k2q_copy;
        {
            std::lock_guard<std::mutex> guard(k2q_bridge_locks_[k]);
            k2q_copy = k2q_bridge_[k];
        }
        if (k2q_copy.empty()) continue;

        if (k2q_copy.size() > M_bridge) {
            k2q_copy.resize(M_bridge);
        }

        uint32_t cur_tgt = k2q_copy[0].second;
        if (cur_tgt >= n_queries) continue;

        std::vector<Neighbor> candidates;
        candidates.reserve(k2q_copy.size());
        for (size_t idx = 1; idx < k2q_copy.size(); ++idx) {
            uint32_t nbr = k2q_copy[idx].second;
            if (nbr == cur_tgt || nbr >= n_queries) continue;
            float d = distance_->compare(query_data_ + cur_tgt * dimension_,
                                         query_data_ + nbr * dimension_, dimension_);
            candidates.emplace_back(nbr, d, false);
        }

        std::vector<uint32_t> pruned;
        if (!candidates.empty()) {
            PruneCandidates(candidates, query_data_ + cur_tgt * dimension_, cur_tgt, query_data_, parameters, pruned);
        }

        {
            std::lock_guard<std::mutex> guard(query_locks_[cur_tgt]);
            query_modal_graph_[cur_tgt] = pruned;
        }
    }

    std::cout << "  [Query] Adding reverse links for Phase 1" << std::endl;
#pragma omp parallel for schedule(dynamic, 256)
    for (uint32_t q = 0; q < n_queries; ++q) {
        QueryGraphAddReverse(q, parameters);
    }

    std::cout << "  [Query] Enforcing degree cap after Phase 1" << std::endl;
#pragma omp parallel for schedule(dynamic, 256)
    for (uint32_t q = 0; q < n_queries; ++q) {
        std::vector<uint32_t> nbr_copy;
        {
            std::lock_guard<std::mutex> guard(query_locks_[q]);
            nbr_copy = query_modal_graph_[q];
        }
        if (nbr_copy.size() <= M_pjbp) continue;

        std::vector<Neighbor> candidates;
        candidates.reserve(nbr_copy.size());
        for (auto nbr : nbr_copy) {
            if (nbr >= n_queries) continue;
            float d = distance_->compare(query_data_ + q * dimension_, query_data_ + nbr * dimension_, dimension_);
            candidates.emplace_back(nbr, d, false);
        }

        std::vector<uint32_t> pruned;
        PruneCandidates(candidates, query_data_ + q * dimension_, q, query_data_, parameters, pruned);

        {
            std::lock_guard<std::mutex> guard(query_locks_[q]);
            query_modal_graph_[q] = pruned;
        }
    }

    std::cout << "  [Query] Phase 2: connectivity enhancement" << std::endl;
    std::vector<std::vector<uint32_t>> new_connect(n_queries);

#pragma omp parallel for schedule(dynamic, 128)
    for (uint32_t q = 0; q < n_queries; ++q) {
        boost::dynamic_bitset<> visited(n_queries, false);
        std::vector<Neighbor> search_retset;
        search_retset.reserve(L_pjpq);
        NeighborPriorityQueue search_pool;
        SearchQueryGraphInternal(search_pool, query_data_ + q * dimension_, q, parameters, visited, search_retset);

        std::vector<Neighbor> filtered;
        filtered.reserve(search_retset.size());
        for (auto& n : search_retset) {
            if (n.id == q) continue;
            filtered.push_back(n);
        }

        std::vector<uint32_t> pruned;
        if (!filtered.empty()) {
            PruneSearchCandidates(filtered, query_data_ + q * dimension_, q, query_data_,
                                  query_modal_graph_, query_connect_graph_, query_locks_, parameters, pruned);
        }
        new_connect[q] = std::move(pruned);
    }

#pragma omp parallel for schedule(dynamic, 128)
    for (uint32_t q = 0; q < n_queries; ++q) {
        std::vector<uint32_t> filtered;
        filtered.reserve(M_pjbp);

        std::vector<uint32_t> modal_copy;
        {
            std::lock_guard<std::mutex> guard(query_locks_[q]);
            modal_copy = query_modal_graph_[q];
        }

        for (auto nbr : new_connect[q]) {
            if (nbr >= n_queries) continue;
            if (std::find(modal_copy.begin(), modal_copy.end(), nbr) != modal_copy.end()) continue;
            if (std::find(filtered.begin(), filtered.end(), nbr) != filtered.end()) continue;
            filtered.push_back(nbr);
            if (filtered.size() >= M_pjbp) break;
        }

        {
            std::lock_guard<std::mutex> guard(query_locks_[q]);
            query_connect_graph_[q] = filtered;
        }
        QuerySupplyAddReverse(q, parameters);
    }
}

void IndexSymGraph::RefreshIndex(const Parameters& parameters) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "Starting Index Refresh" << std::endl;
    std::cout << "========================================" << std::endl;
    InvalidateSearchGraphFastPath();

    auto total_start = std::chrono::high_resolution_clock::now();

    // Phase 1: Refresh all bridges
    std::cout << "\n[Phase 1] Refreshing bridges..." << std::endl;
    RefreshAllBridges(parameters);

    // Phase 2: Refresh key graph from current bridges
    std::cout << "\n[Phase 2] Refreshing key graph..." << std::endl;
    RefreshKeyGraph(parameters);

    // Phase 3: Refresh query graph from current bridges
    std::cout << "\n[Phase 3] Refreshing query graph..." << std::endl;
    RefreshQueryGraph(parameters);

    // Phase 4: Recalculate entry points
    std::cout << "\n[Phase 4] Recalculating entry points..." << std::endl;
    CalculateKeyEp();
    CalculateQueryEp();
    BuildSearchGraphFastPath();
    std::cout << "  Key EP: " << key_ep_ << ", Query EP: " << query_ep_ << std::endl;

    auto total_end = std::chrono::high_resolution_clock::now();
    auto total_duration = std::chrono::duration_cast<std::chrono::duration<double>>(total_end - total_start).count();

    // Statistics
    float key_avg_degree = 0, query_avg_degree = 0;
    uint32_t key_max_degree = 0, query_max_degree = 0;
    uint32_t n_keys = num_keys_.load();
    uint32_t n_queries = num_queries_.load();

    for (uint32_t i = 0; i < n_keys; ++i) {
        auto total_deg = static_cast<uint32_t>(key_modal_graph_[i].size() + key_connect_graph_[i].size());
        key_avg_degree += total_deg;
        key_max_degree = std::max(key_max_degree, total_deg);
    }
    for (uint32_t i = 0; i < n_queries; ++i) {
        auto total_deg = static_cast<uint32_t>(query_modal_graph_[i].size() + query_connect_graph_[i].size());
        query_avg_degree += total_deg;
        query_max_degree = std::max(query_max_degree, total_deg);
    }

    std::cout << "\n========================================" << std::endl;
    std::cout << "Index Refresh Complete" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Total refresh time: " << total_duration << " seconds" << std::endl;
    std::cout << "Key graph avg degree: " << key_avg_degree / n_keys << ", max: " << key_max_degree << std::endl;
    std::cout << "Query graph avg degree: " << query_avg_degree / n_queries << ", max: " << query_max_degree << std::endl;
}

}  // namespace efanna2e
