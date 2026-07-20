#include "index_symgraph_common.h"

namespace efanna2e {
void IndexSymGraph::SearchKeyGraphInternal(NeighborPriorityQueue& search_queue, const float* query,
                                           uint32_t tgt, const Parameters& parameters,
                                           boost::dynamic_bitset<>& visited,
                                           std::vector<Neighbor>& full_retset) {
    uint32_t L_pq = parameters.Get<uint32_t>("L_pjpq");
    search_queue.reserve(L_pq);

    uint32_t cur_num_keys = num_keys_.load();
    if (cur_num_keys == 0 || key_ep_ >= cur_num_keys) {
        return;
    }

    uint32_t start = key_ep_;
    float distance = distance_->compare(key_data_ + start * dimension_, query, dimension_);
    Neighbor nn(start, distance, false);
    search_queue.insert(nn);
    if (start < visited.size()) {
        visited.set(start);
    }

    while (search_queue.has_unexpanded_node()) {
        auto cur_check_node = search_queue.closest_unexpanded();
        auto cur_id = cur_check_node.id;
        full_retset.push_back(cur_check_node);

        if (cur_id >= key_modal_graph_.size()) continue;

        std::vector<uint32_t> nbrs;
        {
            std::lock_guard<std::mutex> guard(key_locks_[cur_id]);
            nbrs = key_modal_graph_[cur_id];
            nbrs.insert(nbrs.end(), key_connect_graph_[cur_id].begin(), key_connect_graph_[cur_id].end());
        }

        for (auto nbr : nbrs) {
            if (nbr >= cur_num_keys || nbr == tgt) continue;
            if (nbr < visited.size() && visited.test(nbr)) continue;
            if (nbr < visited.size()) visited.set(nbr);

            float dist = distance_->compare(key_data_ + nbr * dimension_, query, dimension_);
            search_queue.insert({nbr, dist, false});
        }
    }
}

void IndexSymGraph::SearchQueryGraphInternal(NeighborPriorityQueue& search_queue, const float* query,
                                             uint32_t tgt, const Parameters& parameters,
                                             boost::dynamic_bitset<>& visited,
                                             std::vector<Neighbor>& full_retset) {
    uint32_t L_pq = parameters.Get<uint32_t>("L_pjpq");
    search_queue.reserve(L_pq);

    uint32_t cur_num_queries = num_queries_.load();
    if (cur_num_queries == 0 || query_ep_ >= cur_num_queries) {
        return;
    }

    uint32_t start = query_ep_;
    float distance = distance_->compare(query_data_ + start * dimension_, query, dimension_);
    Neighbor nn(start, distance, false);
    search_queue.insert(nn);
    if (start < visited.size()) {
        visited.set(start);
    }

    while (search_queue.has_unexpanded_node()) {
        auto cur_check_node = search_queue.closest_unexpanded();
        auto cur_id = cur_check_node.id;
        full_retset.push_back(cur_check_node);

        if (cur_id >= query_modal_graph_.size()) continue;

        std::vector<uint32_t> nbrs;
        {
            std::lock_guard<std::mutex> guard(query_locks_[cur_id]);
            nbrs = query_modal_graph_[cur_id];
            nbrs.insert(nbrs.end(), query_connect_graph_[cur_id].begin(),
                        query_connect_graph_[cur_id].end());
        }

        for (auto nbr : nbrs) {
            if (nbr >= cur_num_queries || nbr == tgt) continue;
            if (nbr < visited.size() && visited.test(nbr)) continue;
            if (nbr < visited.size()) visited.set(nbr);

            float dist = distance_->compare(query_data_ + nbr * dimension_, query, dimension_);
            search_queue.insert({nbr, dist, false});
        }
    }
}

void IndexSymGraph::PruneCandidates(std::vector<Neighbor>& candidates, const float* query, uint32_t tgt,
                                    const float* data, const Parameters& parameters,
                                    std::vector<uint32_t>& pruned_list) {
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");

    if (candidates.empty()) return;

    // Remove duplicates and self
    std::vector<Neighbor> unique_candidates;
    std::unordered_set<uint32_t> seen;
    for (auto& c : candidates) {
        if (c.id != tgt && seen.find(c.id) == seen.end()) {
            unique_candidates.push_back(c);
            seen.insert(c.id);
        }
    }

    if (unique_candidates.empty()) return;

    std::sort(unique_candidates.begin(), unique_candidates.end());

    std::vector<uint32_t> result;
    result.reserve(M_pjbp * SYMGRAPH_SLACK);
    result.push_back(unique_candidates[0].id);

    // RNG-style pruning
    for (size_t i = 1; i < unique_candidates.size() && result.size() < M_pjbp; ++i) {
        Neighbor& p = unique_candidates[i];
        bool occlude = false;
        for (size_t t = 0; t < result.size(); ++t) {
            float djk = distance_->compare(data + p.id * dimension_, data + result[t] * dimension_, dimension_);
            if (djk < p.distance) {
                occlude = true;
                break;
            }
        }
        if (!occlude) {
            result.push_back(p.id);
        }
    }

    // If still not enough, add more
    for (size_t i = 1; i < unique_candidates.size() && result.size() < M_pjbp; ++i) {
        if (std::find(result.begin(), result.end(), unique_candidates[i].id) == result.end()) {
            result.push_back(unique_candidates[i].id);
        }
    }

    pruned_list = result;
}

void IndexSymGraph::PruneCandidatesCrossModal(
    std::vector<uint32_t>& candidates, uint32_t tgt, const float* data, const float* cross_modal_data,
    const std::vector<std::vector<std::pair<float, uint32_t>>>& bridges, const Parameters& parameters,
    std::vector<uint32_t>& pruned_list) {
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");

    if (candidates.empty()) return;
    if (tgt >= bridges.size() || bridges[tgt].empty()) return;

    // Remove duplicates and self
    std::vector<uint32_t> unique_candidates;
    std::unordered_set<uint32_t> seen;
    for (uint32_t c : candidates) {
        if (c != tgt && seen.find(c) == seen.end()) {
            unique_candidates.push_back(c);
            seen.insert(c);
        }
    }

    if (unique_candidates.empty()) return;

    // Get target's cross-modal representative (nearest node in other modality)
    uint32_t tgt_cross = bridges[tgt][0].second;

    // Sort by cross-modal proxy distance, but keep RNG occlusion in the original modality.
    std::vector<std::pair<float, uint32_t>> candidates_with_dist;
    candidates_with_dist.reserve(unique_candidates.size());

    for (uint32_t c : unique_candidates) {
        if (c >= bridges.size() || bridges[c].empty()) continue;
        // Get candidate's cross-modal representative
        uint32_t c_cross = bridges[c][0].second;
        // Compute distance in cross-modal space
        float cross_dist = distance_->compare(cross_modal_data + tgt_cross * dimension_,
                                              cross_modal_data + c_cross * dimension_, dimension_);
        candidates_with_dist.push_back({cross_dist, c});
    }

    if (candidates_with_dist.empty()) return;

    // Sort by cross-modal distance
    std::sort(candidates_with_dist.begin(), candidates_with_dist.end());

    std::vector<uint32_t> result;
    result.reserve(M_pjbp * SYMGRAPH_SLACK);
    result.push_back(candidates_with_dist[0].second);

    // RNG-style pruning in the original modality.
    for (size_t i = 1; i < candidates_with_dist.size() && result.size() < M_pjbp; ++i) {
        uint32_t p_id = candidates_with_dist[i].second;
        float p_dist =
            distance_->compare(data + tgt * dimension_, data + p_id * dimension_, dimension_);

        bool occlude = false;
        for (size_t t = 0; t < result.size(); ++t) {
            uint32_t r_id = result[t];
            float djk =
                distance_->compare(data + p_id * dimension_, data + r_id * dimension_, dimension_);
            if (djk < p_dist) {
                occlude = true;
                break;
            }
        }
        if (!occlude) {
            result.push_back(p_id);
        }
    }

    // If still not enough, add more (without RNG constraint)
    for (size_t i = 1; i < candidates_with_dist.size() && result.size() < M_pjbp; ++i) {
        uint32_t c_id = candidates_with_dist[i].second;
        if (std::find(result.begin(), result.end(), c_id) == result.end()) {
            result.push_back(c_id);
        }
    }

    pruned_list = result;
}

void IndexSymGraph::PruneConnectReverseCandidates(uint32_t tgt_node, const float* data,
                                                  const Parameters& parameters,
                                                  std::vector<uint32_t>& candidates) {
    // Uses same-modality distance for reverse-link pruning.
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");

    if (candidates.empty()) return;

    // Build candidates with distance
    std::vector<std::pair<float, uint32_t>> candidates_with_dist;
    candidates_with_dist.reserve(candidates.size());
    std::unordered_set<uint32_t> seen;

    for (uint32_t c : candidates) {
        if (c != tgt_node && seen.find(c) == seen.end()) {
            float dist = distance_->compare(data + tgt_node * dimension_,
                                            data + c * dimension_, dimension_);
            candidates_with_dist.push_back({dist, c});
            seen.insert(c);
        }
    }

    if (candidates_with_dist.empty()) {
        candidates.clear();
        return;
    }

    // Sort by distance
    std::sort(candidates_with_dist.begin(), candidates_with_dist.end());

    // RNG-style pruning
    std::vector<uint32_t> result;
    result.reserve(M_pjbp);
    result.push_back(candidates_with_dist[0].second);

    for (size_t i = 1; i < candidates_with_dist.size() && result.size() < M_pjbp; ++i) {
        float p_dist = candidates_with_dist[i].first;
        uint32_t p_id = candidates_with_dist[i].second;

        bool occlude = false;
        for (size_t t = 0; t < result.size(); ++t) {
            float djk = distance_->compare(data + p_id * dimension_,
                                           data + result[t] * dimension_, dimension_);
            if (djk < p_dist) {
                occlude = true;
                break;
            }
        }
        if (!occlude) {
            result.push_back(p_id);
        }
    }

    // If still not enough, add more without RNG constraint
    for (size_t i = 1; i < candidates_with_dist.size() && result.size() < M_pjbp; ++i) {
        uint32_t c_id = candidates_with_dist[i].second;
        if (std::find(result.begin(), result.end(), c_id) == result.end()) {
            result.push_back(c_id);
        }
    }

    candidates = result;
}

void IndexSymGraph::PruneSearchCandidates(std::vector<Neighbor>& search_pool, const float* query,
                                          uint32_t qid, const float* data, CompactGraph& modal_graph,
                                          CompactGraph& connect_graph, std::vector<std::mutex>& locks,
                                          const Parameters& parameters,
                                          std::vector<uint32_t>& pruned_list) {
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");

    if (search_pool.empty()) return;

    std::sort(search_pool.begin(), search_pool.end());

    std::vector<uint32_t> result;
    result.reserve(M_pjbp * SYMGRAPH_SLACK);

    // Get existing neighbors
    std::unordered_set<uint32_t> src_nbrs;
    if (qid < modal_graph.size()) {
        std::lock_guard<std::mutex> guard(locks[qid]);
        src_nbrs.insert(modal_graph[qid].begin(), modal_graph[qid].end());
        src_nbrs.insert(connect_graph[qid].begin(), connect_graph[qid].end());
    }

    // Find first non-existing node
    size_t start = 0;
    while (start < search_pool.size() &&
           (search_pool[start].id == qid || src_nbrs.count(search_pool[start].id))) {
        ++start;
    }
    if (start >= search_pool.size()) return;

    result.push_back(search_pool[start].id);

    for (size_t i = start + 1; i < search_pool.size() && result.size() < M_pjbp; ++i) {
        Neighbor& p = search_pool[i];
        if (p.id == qid) continue;

        bool occlude = false;
        for (size_t t = 0; t < result.size(); ++t) {
            float djk = distance_->compare(data + p.id * dimension_, data + result[t] * dimension_, dimension_);
            if (djk < p.distance) {
                occlude = true;
                break;
            }
        }
        if (!occlude) {
            result.push_back(p.id);
        }
    }

    pruned_list = result;
}

void IndexSymGraph::KeyGraphAddReverse(uint32_t src_node, const Parameters& parameters) {
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");

    std::vector<uint32_t> nbrs;
    {
        std::lock_guard<std::mutex> guard(key_locks_[src_node]);
        nbrs = key_modal_graph_[src_node];
    }

    // Track which des nodes accepted src_node (for bridge propagation)
    std::vector<uint32_t> accepted_des;

    for (auto des : nbrs) {
        if (des >= key_modal_graph_.size()) continue;

        bool accepted = false;
        {
            std::lock_guard<std::mutex> guard(key_locks_[des]);
            auto& modal_nbrs = key_modal_graph_[des];
            auto& connect_nbrs = key_connect_graph_[des];

            if (std::find(modal_nbrs.begin(), modal_nbrs.end(), src_node) == modal_nbrs.end()) {
                if (modal_nbrs.size() < M_pjbp) {
                    modal_nbrs.push_back(src_node);
                    accepted = true;
                    connect_nbrs.erase(std::remove(connect_nbrs.begin(), connect_nbrs.end(), src_node),
                                       connect_nbrs.end());
                } else {
                    std::vector<uint32_t> candidates;
                    candidates.reserve(modal_nbrs.size() + 1);
                    for (auto n : modal_nbrs) {
                        candidates.push_back(n);
                    }
                    candidates.push_back(src_node);

                    std::vector<uint32_t> pruned;
                    // Use same-modality pruning to avoid extra cross-modal bridge lookups.
                    PruneConnectReverseCandidates(des, key_data_, parameters, candidates);
                    pruned = candidates;

                    if (std::find(pruned.begin(), pruned.end(), src_node) != pruned.end()) {
                        accepted = true;
                    }

                    modal_nbrs = pruned;
                    connect_nbrs.erase(std::remove(connect_nbrs.begin(), connect_nbrs.end(), src_node),
                                       connect_nbrs.end());
                }
            }
        }

        // Record accepted des for bridge propagation (outside lock)
        if (accepted) {
            accepted_des.push_back(des);
        }
    }

    // Propagate bridge info from src_node to all accepted des nodes
    for (uint32_t des : accepted_des) {
        PropagateBridgeK2Q(src_node, des, M_bridge);
    }
}

void IndexSymGraph::QueryGraphAddReverse(uint32_t src_node, const Parameters& parameters) {
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");

    std::vector<uint32_t> nbrs;
    {
        std::lock_guard<std::mutex> guard(query_locks_[src_node]);
        nbrs = query_modal_graph_[src_node];
    }

    // Track which des nodes accepted src_node (for bridge propagation)
    std::vector<uint32_t> accepted_des;

    for (auto des : nbrs) {
        if (des >= query_modal_graph_.size()) continue;

        bool accepted = false;
        {
            std::lock_guard<std::mutex> guard(query_locks_[des]);
            auto& modal_nbrs = query_modal_graph_[des];
            auto& connect_nbrs = query_connect_graph_[des];

            if (std::find(modal_nbrs.begin(), modal_nbrs.end(), src_node) == modal_nbrs.end()) {
                if (modal_nbrs.size() < M_pjbp) {
                    modal_nbrs.push_back(src_node);
                    accepted = true;
                    connect_nbrs.erase(std::remove(connect_nbrs.begin(), connect_nbrs.end(), src_node),
                                       connect_nbrs.end());
                } else {
                    std::vector<uint32_t> candidates;
                    candidates.reserve(modal_nbrs.size() + 1);
                    for (auto n : modal_nbrs) {
                        candidates.push_back(n);
                    }
                    candidates.push_back(src_node);

                    std::vector<uint32_t> pruned;
                    // Use same-modality pruning to avoid extra cross-modal bridge lookups.
                    PruneConnectReverseCandidates(des, query_data_, parameters, candidates);
                    pruned = candidates;

                    if (std::find(pruned.begin(), pruned.end(), src_node) != pruned.end()) {
                        accepted = true;
                    }

                    modal_nbrs = pruned;
                    connect_nbrs.erase(std::remove(connect_nbrs.begin(), connect_nbrs.end(), src_node),
                                       connect_nbrs.end());
                }
            }
        }

        // Record accepted des for bridge propagation (outside lock)
        if (accepted) {
            accepted_des.push_back(des);
        }
    }

    // Propagate bridge info from src_node to all accepted des nodes
    for (uint32_t des : accepted_des) {
        PropagateBridgeQ2K(src_node, des, M_bridge);
    }
}

void IndexSymGraph::KeySupplyAddReverse(uint32_t src_node, const Parameters& parameters) {
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");

    std::vector<uint32_t> nbrs;
    {
        std::lock_guard<std::mutex> guard(key_locks_[src_node]);
        nbrs = key_connect_graph_[src_node];
    }

    for (auto des : nbrs) {
        if (des >= key_connect_graph_.size()) continue;

        bool need_prune = false;
        std::vector<uint32_t> candidates;

        {
            std::lock_guard<std::mutex> guard(key_locks_[des]);
            auto& connect_nbrs = key_connect_graph_[des];
            auto& modal_nbrs = key_modal_graph_[des];

            // Skip if already in modal neighbors
            if (std::find(modal_nbrs.begin(), modal_nbrs.end(), src_node) != modal_nbrs.end()) {
                continue;
            }

            // Skip if already in connect neighbors
            if (std::find(connect_nbrs.begin(), connect_nbrs.end(), src_node) != connect_nbrs.end()) {
                continue;
            }

            if (connect_nbrs.size() < M_pjbp) {
                connect_nbrs.push_back(src_node);
            } else {
                // Need pruning - copy candidates
                need_prune = true;
                candidates.reserve(connect_nbrs.size() + 1);
                for (uint32_t n : connect_nbrs) {
                    candidates.push_back(n);
                }
                candidates.push_back(src_node);
            }
        }

        if (need_prune) {
            // Prune outside lock
            PruneConnectReverseCandidates(des, key_data_, parameters, candidates);

            // Write back with lock
            std::lock_guard<std::mutex> guard(key_locks_[des]);
            key_connect_graph_[des] = candidates;
        }
    }
}

void IndexSymGraph::QuerySupplyAddReverse(uint32_t src_node, const Parameters& parameters) {
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");

    std::vector<uint32_t> nbrs;
    {
        std::lock_guard<std::mutex> guard(query_locks_[src_node]);
        nbrs = query_connect_graph_[src_node];
    }

    for (auto des : nbrs) {
        if (des >= query_connect_graph_.size()) continue;

        bool need_prune = false;
        std::vector<uint32_t> candidates;

        {
            std::lock_guard<std::mutex> guard(query_locks_[des]);
            auto& connect_nbrs = query_connect_graph_[des];
            auto& modal_nbrs = query_modal_graph_[des];

            // Skip if already in modal neighbors
            if (std::find(modal_nbrs.begin(), modal_nbrs.end(), src_node) != modal_nbrs.end()) {
                continue;
            }

            // Skip if already in connect neighbors
            if (std::find(connect_nbrs.begin(), connect_nbrs.end(), src_node) != connect_nbrs.end()) {
                continue;
            }

            if (connect_nbrs.size() < M_pjbp) {
                connect_nbrs.push_back(src_node);
            } else {
                // Need pruning - copy candidates
                need_prune = true;
                candidates.reserve(connect_nbrs.size() + 1);
                for (uint32_t n : connect_nbrs) {
                    candidates.push_back(n);
                }
                candidates.push_back(src_node);
            }
        }

        if (need_prune) {
            // Prune outside lock
            PruneConnectReverseCandidates(des, query_data_, parameters, candidates);

            // Write back with lock
            std::lock_guard<std::mutex> guard(query_locks_[des]);
            query_connect_graph_[des] = candidates;
        }
    }
}

void IndexSymGraph::UpdateQ2KBridge(uint32_t query_id, uint32_t new_key_id, const float* new_key_vec,
                                    uint32_t M_bridge) {
    if (query_id >= q2k_bridge_.size()) return;

    std::lock_guard<std::mutex> guard(q2k_bridge_locks_[query_id]);
    auto& bridge = q2k_bridge_[query_id];

    float new_dist = distance_->compare(query_data_ + query_id * dimension_, new_key_vec, dimension_);

    if (bridge.empty()) {
        bridge.push_back({new_dist, new_key_id});
        return;
    }

    // Quick check: if bridge is full and new element is farther than all existing, skip
    if (bridge.size() >= M_bridge && new_dist >= bridge.back().first) {
        return;
    }

    // Bridge stores (distance, id) pairs sorted by distance
    // Find insertion position using binary search on stored distances
    size_t insert_pos = std::lower_bound(bridge.begin(), bridge.end(),
                                          std::make_pair(new_dist, new_key_id)) - bridge.begin();

    if (bridge.size() < M_bridge) {
        // Insert at position
        bridge.insert(bridge.begin() + insert_pos, {new_dist, new_key_id});
    } else if (insert_pos < M_bridge) {
        // Insert and remove last
        bridge.insert(bridge.begin() + insert_pos, {new_dist, new_key_id});
        bridge.pop_back();
    }
}

void IndexSymGraph::UpdateK2QBridge(uint32_t key_id, uint32_t new_query_id, const float* new_query_vec,
                                    uint32_t M_bridge) {
    if (key_id >= k2q_bridge_.size()) return;

    std::lock_guard<std::mutex> guard(k2q_bridge_locks_[key_id]);
    auto& bridge = k2q_bridge_[key_id];

    float new_dist = distance_->compare(key_data_ + key_id * dimension_, new_query_vec, dimension_);

    if (bridge.empty()) {
        bridge.push_back({new_dist, new_query_id});
        return;
    }

    // Quick check: if bridge is full and new element is farther than all existing, skip
    if (bridge.size() >= M_bridge && new_dist >= bridge.back().first) {
        return;
    }

    // Bridge stores (distance, id) pairs sorted by distance
    // Find insertion position using binary search on stored distances
    size_t insert_pos = std::lower_bound(bridge.begin(), bridge.end(),
                                          std::make_pair(new_dist, new_query_id)) - bridge.begin();

    if (bridge.size() < M_bridge) {
        // Insert at position
        bridge.insert(bridge.begin() + insert_pos, {new_dist, new_query_id});
    } else if (insert_pos < M_bridge) {
        // Insert and remove last
        bridge.insert(bridge.begin() + insert_pos, {new_dist, new_query_id});
        bridge.pop_back();
    }
}

void IndexSymGraph::PropagateBridgeK2Q(uint32_t src_node, uint32_t des_node, uint32_t M_bridge) {
    // Propagate src_node's k2q_bridge to des_node
    // src_node is a new node with fresh bridge info
    // des_node is an old node that needs bridge update

    if (src_node >= k2q_bridge_.size() || des_node >= k2q_bridge_.size()) return;

    // Get src's bridge (new node, bridge is fresh)
    std::vector<std::pair<float, uint32_t>> src_bridge;
    {
        std::lock_guard<std::mutex> guard(k2q_bridge_locks_[src_node]);
        src_bridge = k2q_bridge_[src_node];
    }

    // Propagate top_k queries from src to des
    const uint32_t top_k = std::min((uint32_t)10, (uint32_t)src_bridge.size());
    for (uint32_t i = 0; i < top_k; ++i) {
        uint32_t q = src_bridge[i].second;
        if (q < num_queries_.load()) {
            UpdateK2QBridge(des_node, q, query_data_ + q * dimension_, M_bridge);
        }
    }
}

void IndexSymGraph::PropagateBridgeQ2K(uint32_t src_node, uint32_t des_node, uint32_t M_bridge) {
    // Propagate src_node's q2k_bridge to des_node
    // src_node is a new node with fresh bridge info
    // des_node is an old node that needs bridge update

    if (src_node >= q2k_bridge_.size() || des_node >= q2k_bridge_.size()) return;

    // Get src's bridge (new node, bridge is fresh)
    std::vector<std::pair<float, uint32_t>> src_bridge;
    {
        std::lock_guard<std::mutex> guard(q2k_bridge_locks_[src_node]);
        src_bridge = q2k_bridge_[src_node];
    }

    // Propagate top_k keys from src to des
    const uint32_t top_k = std::min((uint32_t)10, (uint32_t)src_bridge.size());
    for (uint32_t i = 0; i < top_k; ++i) {
        uint32_t k = src_bridge[i].second;
        if (k < num_keys_.load()) {
            UpdateQ2KBridge(des_node, k, key_data_ + k * dimension_, M_bridge);
        }
    }
}

void IndexSymGraph::CalculateKeyEp() {
    uint32_t n = num_keys_.load();
    if (n == 0) {
        key_ep_ = 0;
        return;
    }

    // Calculate centroid
    std::vector<float> center(dimension_, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        for (size_t d = 0; d < dimension_; ++d) {
            center[d] += key_data_[i * dimension_ + d];
        }
    }
    for (size_t d = 0; d < dimension_; ++d) {
        center[d] /= (float)n;
    }

    // Find closest to centroid
    float min_dist = std::numeric_limits<float>::max();
    uint32_t closest = 0;
    for (size_t i = 0; i < n; ++i) {
        float dist = 0;
        for (size_t d = 0; d < dimension_; ++d) {
            float diff = center[d] - key_data_[i * dimension_ + d];
            dist += diff * diff;
        }
        if (dist < min_dist) {
            min_dist = dist;
            closest = i;
        }
    }

    key_ep_ = closest;
}

void IndexSymGraph::CalculateQueryEp() {
    uint32_t n = num_queries_.load();
    if (n == 0) {
        query_ep_ = 0;
        return;
    }

    std::vector<float> center(dimension_, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        for (size_t d = 0; d < dimension_; ++d) {
            center[d] += query_data_[i * dimension_ + d];
        }
    }
    for (size_t d = 0; d < dimension_; ++d) {
        center[d] /= (float)n;
    }

    float min_dist = std::numeric_limits<float>::max();
    uint32_t closest = 0;
    for (size_t i = 0; i < n; ++i) {
        float dist = 0;
        for (size_t d = 0; d < dimension_; ++d) {
            float diff = center[d] - query_data_[i * dimension_ + d];
            dist += diff * diff;
        }
        if (dist < min_dist) {
            min_dist = dist;
            closest = i;
        }
    }

    query_ep_ = closest;
}


}  // namespace efanna2e
