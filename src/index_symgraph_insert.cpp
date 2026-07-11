#include "index_symgraph_common.h"

namespace efanna2e {
void IndexSymGraph::AddKeyWithId(const float* key_vec, uint32_t k_new, const Parameters& parameters) {
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");
    uint32_t L_pjpq = parameters.Get<uint32_t>("L_pjpq");
    uint32_t M_cross = 1;  // Use the strongest query anchor for phase-1 candidates.
    uint32_t M_q2k_update = GetOptionalParameter<uint32_t>(parameters, "M_q2k_update", M_bridge);

    if (k_new >= key_modal_graph_.size()) {
        return;  // Exceeds capacity
    }

    // Step 1: Search query graph for M_bridge q_context (Cross-modal search)
    auto t1 = std::chrono::high_resolution_clock::now();

    boost::dynamic_bitset<> visited(num_queries_.load(), false);
    std::vector<Neighbor> full_retset;
    full_retset.reserve(L_pjpq);
    NeighborPriorityQueue search_pool;

    if (num_queries_.load() > 0) {
        SearchQueryGraphInternal(search_pool, key_vec, k_new, parameters, visited, full_retset);
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t2 - t1).count();
    time_cross_modal_search_.store(time_cross_modal_search_.load() + elapsed);

    // Get q_context from priority queue - collect M_bridge for update
    std::vector<uint32_t> q_context;
    uint32_t q_context_size = M_q2k_update;
    for (size_t i = 0; i < std::min((size_t)q_context_size, search_pool.size()); ++i) {
        q_context.push_back(search_pool[i].id);
    }

    // Step 2: Bridge maintenance
    t1 = std::chrono::high_resolution_clock::now();

    // Update k2q_bridge_[k_new] with (distance, id) pairs
    if (k_new < k2q_bridge_.size()) {
        std::lock_guard<std::mutex> guard(k2q_bridge_locks_[k_new]);
        k2q_bridge_[k_new].clear();
        for (size_t i = 0; i < std::min((size_t)M_bridge, search_pool.size()); ++i) {
            k2q_bridge_[k_new].push_back({search_pool[i].distance, search_pool[i].id});
        }
    }

    // Step 2: Collect cross-modal candidates from top M_cross queries
    std::vector<Neighbor> cross_modal_candidates;
    std::unordered_set<uint32_t> seen_keys;

    for (size_t i = 0; i < std::min((size_t)M_cross, q_context.size()); ++i) {
        uint32_t q = q_context[i];

        // Get key neighbors from q2k_bridge_[q]
        std::vector<std::pair<float, uint32_t>> k_neighbors;
        if (q < q2k_bridge_.size()) {
            std::lock_guard<std::mutex> guard(q2k_bridge_locks_[q]);
            k_neighbors = q2k_bridge_[q];  // Copy (distance, id) pairs
        }

        for (const auto& [dist, k] : k_neighbors) {  // Extract key id from pair
            if (k != k_new && k < num_keys_.load() && seen_keys.find(k) == seen_keys.end()) {
                float dist = distance_->compare(key_data_ + k * dimension_, key_vec, dimension_);
                cross_modal_candidates.emplace_back(k, dist, false);
                seen_keys.insert(k);
            }
        }
    }

    // Update q2k_bridge_ for the configured query-update budget in q_context.
    for (size_t i = 0; i < q_context.size(); ++i) {
        UpdateQ2KBridge(q_context[i], k_new, key_vec, M_bridge);
    }

    t2 = std::chrono::high_resolution_clock::now();
    elapsed = std::chrono::duration<double>(t2 - t1).count();
    time_bridge_maintenance_.store(time_bridge_maintenance_.load() + elapsed);

    // Step 3: Phase 1 - Cross-modal neighbor pruning
    t1 = std::chrono::high_resolution_clock::now();

    std::vector<uint32_t> phase1_neighbors;
    if (!cross_modal_candidates.empty()) {
        std::vector<uint32_t> candidate_ids;
        candidate_ids.reserve(cross_modal_candidates.size());
        for (const auto& cand : cross_modal_candidates) {
            candidate_ids.push_back(cand.id);
        }
        PruneCandidatesCrossModal(candidate_ids, k_new, key_data_, query_data_, k2q_bridge_, parameters,
                                  phase1_neighbors);
    }

    {
        std::lock_guard<std::mutex> guard(key_locks_[k_new]);
        key_modal_graph_[k_new] = phase1_neighbors;
    }
    KeyGraphAddReverse(k_new, parameters);

    t2 = std::chrono::high_resolution_clock::now();
    elapsed = std::chrono::duration<double>(t2 - t1).count();
    time_phase1_build_.store(time_phase1_build_.load() + elapsed);

    // Step 4: Phase 2 - Connectivity enhancement
    if (num_keys_.load() > 1 && key_ep_ < num_keys_.load()) {
        // Same-modal search
        t1 = std::chrono::high_resolution_clock::now();

        boost::dynamic_bitset<> visited2(num_keys_.load(), false);
        std::vector<Neighbor> search_retset;
        search_retset.reserve(L_pjpq);
        NeighborPriorityQueue search_pool2;

        SearchKeyGraphInternal(search_pool2, key_vec, k_new, parameters, visited2, search_retset);

        t2 = std::chrono::high_resolution_clock::now();
        elapsed = std::chrono::duration<double>(t2 - t1).count();
        time_same_modal_search_.store(time_same_modal_search_.load() + elapsed);

        // Phase 2 build
        t1 = std::chrono::high_resolution_clock::now();

        // Filter out existing neighbors
        std::unordered_set<uint32_t> existing(phase1_neighbors.begin(), phase1_neighbors.end());
        existing.insert(k_new);

        std::vector<Neighbor> filtered;
        for (auto& n : search_retset) {
            if (existing.find(n.id) == existing.end()) {
                filtered.push_back(n);
            }
        }

        std::vector<uint32_t> phase2_neighbors;
        if (!filtered.empty()) {
            PruneSearchCandidates(filtered, key_vec, k_new, key_data_, key_modal_graph_,
                                  key_connect_graph_, key_locks_, parameters,
                                  phase2_neighbors);
        }

        // Add to supply_nbrs_ and reverse links
        if (!phase2_neighbors.empty()) {
            {
                std::lock_guard<std::mutex> guard(key_locks_[k_new]);
                key_connect_graph_[k_new].clear();
                for (uint32_t nbr : phase2_neighbors) {
                    if (std::find(key_modal_graph_[k_new].begin(), key_modal_graph_[k_new].end(), nbr) ==
                        key_modal_graph_[k_new].end()) {
                        key_connect_graph_[k_new].push_back(nbr);
                    }
                }
            }
            KeySupplyAddReverse(k_new, parameters);
        }

        t2 = std::chrono::high_resolution_clock::now();
        elapsed = std::chrono::duration<double>(t2 - t1).count();
        time_phase2_build_.store(time_phase2_build_.load() + elapsed);
    }
}

uint32_t IndexSymGraph::AddQuery(const float* query_vec, const Parameters& parameters) {
    InvalidateSearchGraphFastPath();
    uint32_t q_new = num_queries_.fetch_add(1);
    if (q_new >= query_modal_graph_.size()) {
        return q_new;
    }
    uint32_t enable_local_key_repair =
        GetOptionalParameter<uint32_t>(parameters, "enable_query_local_key_repair", 0);
    if (enable_local_key_repair != 0) {
        AddQueryWithLocalKeyRepairWithId(query_vec, q_new, parameters);
    } else {
        AddQueryWithId(query_vec, q_new, parameters);
    }
    return q_new;
}

void IndexSymGraph::AddQueryWithId(const float* query_vec, uint32_t q_new, const Parameters& parameters) {
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");
    uint32_t L_pjpq = parameters.Get<uint32_t>("L_pjpq");
    uint32_t M_cross = 1;  // Use the strongest key anchor for phase-1 candidates.
    uint32_t M_k2q_update = GetOptionalParameter<uint32_t>(parameters, "M_k2q_update", M_bridge);

    if (q_new >= query_modal_graph_.size()) {
        return;
    }

    // Step 1: Search key graph for M_bridge k_context (Cross-modal search)
    auto t1 = std::chrono::high_resolution_clock::now();

    boost::dynamic_bitset<> visited(num_keys_.load(), false);
    std::vector<Neighbor> full_retset;
    full_retset.reserve(L_pjpq);
    NeighborPriorityQueue search_pool;

    if (num_keys_.load() > 0) {
        SearchKeyGraphInternal(search_pool, query_vec, q_new, parameters, visited, full_retset);
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t2 - t1).count();
    time_cross_modal_search_.store(time_cross_modal_search_.load() + elapsed);

    // Get k_context from priority queue - collect M_bridge for update
    std::vector<uint32_t> k_context;
    uint32_t k_context_size = M_k2q_update;
    for (size_t i = 0; i < std::min((size_t)k_context_size, search_pool.size()); ++i) {
        k_context.push_back(search_pool[i].id);
    }

    // Step 2: Bridge maintenance
    t1 = std::chrono::high_resolution_clock::now();

    // Update q2k_bridge_[q_new] with (distance, id) pairs
    if (q_new < q2k_bridge_.size()) {
        std::lock_guard<std::mutex> guard(q2k_bridge_locks_[q_new]);
        q2k_bridge_[q_new].clear();
        for (size_t i = 0; i < std::min((size_t)M_bridge, search_pool.size()); ++i) {
            q2k_bridge_[q_new].push_back({search_pool[i].distance, search_pool[i].id});
        }
    }

    // Step 2: Collect cross-modal candidates from top M_cross keys
    std::vector<Neighbor> cross_modal_candidates;
    std::unordered_set<uint32_t> seen_queries;

    for (size_t i = 0; i < std::min((size_t)M_cross, k_context.size()); ++i) {
        uint32_t k = k_context[i];

        std::vector<std::pair<float, uint32_t>> q_neighbors;
        if (k < k2q_bridge_.size()) {
            std::lock_guard<std::mutex> guard(k2q_bridge_locks_[k]);
            q_neighbors = k2q_bridge_[k];  // Copy (distance, id) pairs
        }

        for (const auto& [dist, q] : q_neighbors) {  // Extract query id from pair
            if (q != q_new && q < num_queries_.load() && seen_queries.find(q) == seen_queries.end()) {
                float dist = distance_->compare(query_data_ + q * dimension_, query_vec, dimension_);
                cross_modal_candidates.emplace_back(q, dist, false);
                seen_queries.insert(q);
            }
        }
    }

    // Update k2q_bridge_ for the configured key-update budget in k_context.
    for (size_t i = 0; i < k_context.size(); ++i) {
        UpdateK2QBridge(k_context[i], q_new, query_vec, M_bridge);
    }

    t2 = std::chrono::high_resolution_clock::now();
    elapsed = std::chrono::duration<double>(t2 - t1).count();
    time_bridge_maintenance_.store(time_bridge_maintenance_.load() + elapsed);

    // Step 3: Phase 1 - Cross-modal neighbor pruning
    t1 = std::chrono::high_resolution_clock::now();

    std::vector<uint32_t> phase1_neighbors;
    if (!cross_modal_candidates.empty()) {
        PruneCandidates(cross_modal_candidates, query_vec, q_new, query_data_, parameters, phase1_neighbors);
    }

    {
        std::lock_guard<std::mutex> guard(query_locks_[q_new]);
        query_modal_graph_[q_new] = phase1_neighbors;
    }
    QueryGraphAddReverse(q_new, parameters);

    t2 = std::chrono::high_resolution_clock::now();
    elapsed = std::chrono::duration<double>(t2 - t1).count();
    time_phase1_build_.store(time_phase1_build_.load() + elapsed);

    // Step 4: Phase 2 - Connectivity enhancement
    if (num_queries_.load() > 1 && query_ep_ < num_queries_.load()) {
        // Same-modal search
        t1 = std::chrono::high_resolution_clock::now();

        boost::dynamic_bitset<> visited2(num_queries_.load(), false);
        std::vector<Neighbor> search_retset;
        search_retset.reserve(L_pjpq);
        NeighborPriorityQueue search_pool2;

        SearchQueryGraphInternal(search_pool2, query_vec, q_new, parameters, visited2, search_retset);

        t2 = std::chrono::high_resolution_clock::now();
        elapsed = std::chrono::duration<double>(t2 - t1).count();
        time_same_modal_search_.store(time_same_modal_search_.load() + elapsed);

        // Phase 2 build
        t1 = std::chrono::high_resolution_clock::now();

        std::unordered_set<uint32_t> existing(phase1_neighbors.begin(), phase1_neighbors.end());
        existing.insert(q_new);

        std::vector<Neighbor> filtered;
        for (auto& n : search_retset) {
            if (existing.find(n.id) == existing.end()) {
                filtered.push_back(n);
            }
        }

        std::vector<uint32_t> phase2_neighbors;
        if (!filtered.empty()) {
            PruneSearchCandidates(filtered, query_vec, q_new, query_data_, query_modal_graph_,
                                  query_connect_graph_, query_locks_, parameters,
                                  phase2_neighbors);
        }

        if (!phase2_neighbors.empty()) {
            {
                std::lock_guard<std::mutex> guard(query_locks_[q_new]);
                query_connect_graph_[q_new].clear();
                for (uint32_t nbr : phase2_neighbors) {
                    if (std::find(query_modal_graph_[q_new].begin(), query_modal_graph_[q_new].end(), nbr) ==
                        query_modal_graph_[q_new].end()) {
                        query_connect_graph_[q_new].push_back(nbr);
                    }
                }
            }
            QuerySupplyAddReverse(q_new, parameters);
        }

        t2 = std::chrono::high_resolution_clock::now();
        elapsed = std::chrono::duration<double>(t2 - t1).count();
        time_phase2_build_.store(time_phase2_build_.load() + elapsed);
    }
}

void IndexSymGraph::AddQueryWithLocalKeyRepairWithId(const float* query_vec, uint32_t q_new,
                                                    const Parameters& parameters) {
    AddQueryWithId(query_vec, q_new, parameters);
    RepairKeyModalNeighborhoodFromQuery(q_new, parameters);
}

void IndexSymGraph::BatchAddQueriesWithIds(uint32_t query_begin_id, uint32_t query_end_id,
                                          const Parameters& parameters) {
    if (query_end_id <= query_begin_id) {
        return;
    }
    if (query_end_id > query_modal_graph_.size()) {
        throw std::runtime_error("BatchAddQueriesWithIds exceeds reserved query capacity.");
    }
    if (query_data_ == nullptr) {
        throw std::runtime_error("query_data must be set before BatchAddQueriesWithIds.");
    }

    uint32_t num_threads = GetOptionalParameter<uint32_t>(parameters, "num_threads", 1);
    uint32_t enable_local_key_repair =
        GetOptionalParameter<uint32_t>(parameters, "enable_query_local_key_repair", 0);

    if (enable_local_key_repair != 0) {
        InvalidateSearchGraphFastPath();
    }

    num_queries_.store(query_end_id);
    omp_set_num_threads(num_threads);

#pragma omp parallel for schedule(dynamic, 64)
    for (uint32_t qid = query_begin_id; qid < query_end_id; ++qid) {
        const float* query_vec = query_data_ + static_cast<size_t>(qid) * dimension_;
        if (enable_local_key_repair != 0) {
            AddQueryWithLocalKeyRepairWithId(query_vec, qid, parameters);
        } else {
            AddQueryWithId(query_vec, qid, parameters);
        }
    }

    if (enable_local_key_repair != 0) {
        BuildSearchGraphFastPath();
    }
}

void IndexSymGraph::RemoveKeyModalReverseLinks(uint32_t key_id) {
    if (key_id >= key_modal_graph_.size()) {
        return;
    }

    std::vector<uint32_t> affected;
    {
        std::lock_guard<std::mutex> guard(key_locks_[key_id]);
        affected = key_modal_graph_[key_id];
    }

    for (uint32_t nbr : affected) {
        if (nbr >= key_modal_graph_.size()) {
            continue;
        }
        std::lock_guard<std::mutex> guard(key_locks_[nbr]);
        auto& modal_nbrs = key_modal_graph_[nbr];
        modal_nbrs.erase(std::remove(modal_nbrs.begin(), modal_nbrs.end(), key_id), modal_nbrs.end());
    }
}

void IndexSymGraph::RepairKeyModalNeighborhoodFromQuery(uint32_t query_id, const Parameters& parameters) {
    uint32_t cur_num_queries = num_queries_.load();
    uint32_t cur_num_keys = num_keys_.load();
    if (query_id >= cur_num_queries || query_id >= q2k_bridge_.size() || cur_num_keys == 0) {
        return;
    }

    uint32_t M_sq = GetOptionalParameter<uint32_t>(parameters, "query_local_key_repair_M_sq",
                                                   parameters.Get<uint32_t>("M_bridge"));
    uint32_t add_reverse = GetOptionalParameter<uint32_t>(parameters, "query_local_key_repair_add_reverse", 1);
    if (M_sq == 0) {
        return;
    }

    std::vector<std::pair<float, uint32_t>> q2k_copy;
    {
        std::lock_guard<std::mutex> guard(q2k_bridge_locks_[query_id]);
        q2k_copy = q2k_bridge_[query_id];
    }
    if (q2k_copy.size() < 2) {
        return;
    }

    uint32_t anchor_key = q2k_copy[0].second;
    if (anchor_key >= cur_num_keys || anchor_key >= key_modal_graph_.size()) {
        return;
    }

    const float* anchor_vec = key_data_ + static_cast<size_t>(anchor_key) * dimension_;

    std::vector<uint32_t> existing_modal;
    {
        std::lock_guard<std::mutex> guard(key_locks_[anchor_key]);
        existing_modal = key_modal_graph_[anchor_key];
    }

    std::vector<Neighbor> candidates;
    candidates.reserve(existing_modal.size() + std::min<size_t>(M_sq, q2k_copy.size() - 1));
    std::unordered_set<uint32_t> seen;

    for (uint32_t kid : existing_modal) {
        if (kid >= cur_num_keys || kid == anchor_key || !seen.insert(kid).second) {
            continue;
        }
        float dist = distance_->compare(anchor_vec, key_data_ + static_cast<size_t>(kid) * dimension_, dimension_);
        candidates.emplace_back(kid, dist, false);
    }

    size_t added_from_query = 0;
    for (size_t i = 1; i < q2k_copy.size() && added_from_query < M_sq; ++i) {
        uint32_t kid = q2k_copy[i].second;
        if (kid >= cur_num_keys || kid == anchor_key || !seen.insert(kid).second) {
            continue;
        }
        float dist = distance_->compare(anchor_vec, key_data_ + static_cast<size_t>(kid) * dimension_, dimension_);
        candidates.emplace_back(kid, dist, false);
        ++added_from_query;
    }
    if (candidates.empty()) {
        return;
    }

    std::vector<uint32_t> pruned_modal;
    PruneCandidates(candidates, anchor_vec, anchor_key, key_data_, parameters, pruned_modal);
    if (pruned_modal.empty()) {
        return;
    }

    RemoveKeyModalReverseLinks(anchor_key);
    {
        std::lock_guard<std::mutex> guard(key_locks_[anchor_key]);
        key_modal_graph_[anchor_key] = pruned_modal;
    }
    if (add_reverse != 0) {
        KeyGraphAddReverse(anchor_key, parameters);
    }
}

}  // namespace efanna2e
