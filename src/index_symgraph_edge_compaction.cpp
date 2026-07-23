#include "index_symgraph_common.h"

namespace efanna2e {

void IndexSymGraph::EdgeCompactionWithQ2K(const Parameters& parameters) {
    uint32_t n_keys = num_keys_.load();
    uint32_t n_queries = num_queries_.load();
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");
    uint32_t M_sq = GetOptionalParameter<uint32_t>(parameters, "M_sq", M_bridge);
    uint32_t M = parameters.Get<uint32_t>("M");
    uint32_t L = GetOptionalParameter<uint32_t>(parameters, "L_edge_compaction",
                                                     parameters.Get<uint32_t>("L"));
    uint32_t enable_navigation_compaction =
        GetOptionalParameter<uint32_t>(parameters, "enable_navigation_compaction", 1);
    uint32_t num_threads = GetOptionalParameter<uint32_t>(parameters, "num_threads", 1);

    if (n_keys == 0 || n_queries == 0) {
        std::cout << "  [Key] Skip Q2K-driven edge compaction due to empty data" << std::endl;
        return;
    }
    if (key_data_ == nullptr || query_data_ == nullptr) {
        throw std::runtime_error("Key/query data must be set before Q2K-driven edge compaction.");
    }
    if (q2k_bridge_.size() < n_queries) {
        throw std::runtime_error("q2k_bridge is not loaded or has insufficient size.");
    }
    if (key_locks_.size() < n_keys) {
        key_locks_ = std::vector<std::mutex>(n_keys);
    }
    if (q2k_bridge_locks_.size() < n_queries) {
        q2k_bridge_locks_ = std::vector<std::mutex>(n_queries);
    }

    Parameters compaction_params = parameters;
    compaction_params.Set<uint32_t>("L", L);

    std::cout << "\n========================================" << std::endl;
    std::cout << "Edge Compaction with Q2K" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "  Keys: " << n_keys << ", Queries: " << n_queries
              << ", M_sq: " << M_sq << ", M: " << M
              << ", L: " << L << std::endl;

    std::vector<std::vector<uint32_t>> nn_by_query(n_queries);
#pragma omp parallel for schedule(dynamic, 64)
    for (uint32_t q = 0; q < n_queries; ++q) {
        std::vector<uint32_t> ids;
        {
            std::lock_guard<std::mutex> guard(q2k_bridge_locks_[q]);
            ids.reserve(q2k_bridge_[q].size());
            for (const auto& pair : q2k_bridge_[q]) {
                ids.push_back(pair.second);
            }
        }
        nn_by_query[q] = std::move(ids);
    }

    key_aux_graph_.assign(n_keys, {});
    if (key_nav_graph_.size() != n_keys) {
        key_nav_graph_.resize(n_keys);
    }
    std::vector<std::vector<uint32_t>> supply_nbrs(n_keys);

    std::atomic<uint64_t> phase1_attempt{0};
    std::atomic<uint64_t> phase1_accepted{0};
    std::atomic<uint64_t> phase2_attempt{0};
    std::atomic<uint64_t> phase2_accepted{0};
    const uint32_t compaction_slack = SYMGRAPH_SLACK;

    auto prune_auxiliary_list = [&](uint32_t tgt, std::vector<uint32_t>& candidates,
                                    std::vector<uint32_t>& pruned_list) {
        pruned_list.clear();
        if (candidates.empty()) return;
        PruneAuxiliary(candidates, tgt, key_data_, query_data_, k2q_bridge_, compaction_params, pruned_list);
    };

    auto prune_navigation_list = [&](uint32_t tgt, std::vector<uint32_t>& candidates,
                                     std::vector<uint32_t>& pruned_list) {
        pruned_list.clear();
        if (candidates.empty()) return;

        std::vector<std::pair<float, uint32_t>> candidates_with_dist;
        candidates_with_dist.reserve(candidates.size());
        std::unordered_set<uint32_t> seen;
        for (uint32_t c : candidates) {
            if (c == tgt || seen.find(c) != seen.end()) continue;
            float dist = distance_->compare(key_data_ + tgt * dimension_, key_data_ + c * dimension_, dimension_);
            candidates_with_dist.push_back({dist, c});
            seen.insert(c);
        }
        if (candidates_with_dist.empty()) return;

        std::sort(candidates_with_dist.begin(), candidates_with_dist.end());

        std::vector<uint32_t> result;
        result.reserve(M * compaction_slack);
        result.push_back(candidates_with_dist[0].second);

        for (size_t i = 1; i < candidates_with_dist.size() && result.size() < M; ++i) {
            float p_dist = candidates_with_dist[i].first;
            uint32_t p_id = candidates_with_dist[i].second;

            bool occlude = false;
            for (uint32_t r_id : result) {
                float djk = distance_->compare(key_data_ + p_id * dimension_,
                                               key_data_ + r_id * dimension_, dimension_);
                if (djk < p_dist) {
                    occlude = true;
                    break;
                }
            }
            if (!occlude) {
                result.push_back(p_id);
            }
        }

        pruned_list = std::move(result);
    };

    auto projection_add_reverse = [&](uint32_t src_node) {
        if (src_node >= key_aux_graph_.size()) return;
        std::vector<uint32_t> nbrs;
        {
            std::lock_guard<std::mutex> guard(key_locks_[src_node]);
            nbrs = key_aux_graph_[src_node];
        }

        for (uint32_t des : nbrs) {
            if (des >= key_aux_graph_.size()) continue;
            bool need_prune = false;
            std::vector<uint32_t> candidates;
            {
                std::lock_guard<std::mutex> guard(key_locks_[des]);
                auto& des_nbrs = key_aux_graph_[des];
                if (std::find(des_nbrs.begin(), des_nbrs.end(), src_node) != des_nbrs.end()) {
                    continue;
                }

                phase1_attempt.fetch_add(1);
                if (des_nbrs.size() < M) {
                    des_nbrs.push_back(src_node);
                    phase1_accepted.fetch_add(1);
                } else {
                    need_prune = true;
                    candidates.reserve(des_nbrs.size() + 1);
                    candidates.insert(candidates.end(), des_nbrs.begin(), des_nbrs.end());
                    candidates.push_back(src_node);
                }
            }

            if (need_prune) {
                std::vector<uint32_t> pruned;
                prune_auxiliary_list(des, candidates, pruned);
                if (std::find(pruned.begin(), pruned.end(), src_node) != pruned.end()) {
                    phase1_accepted.fetch_add(1);
                }
                std::lock_guard<std::mutex> guard(key_locks_[des]);
                key_aux_graph_[des] = std::move(pruned);
            }
        }
    };

    auto search_supply_graph_internal = [&](NeighborPriorityQueue& search_queue, const float* query,
                                            uint32_t tgt, boost::dynamic_bitset<>& visited,
                                            std::vector<Neighbor>& full_retset) {
        search_queue.reserve(L);
        uint32_t start = key_ep_;
        if (start >= n_keys) return;

        float dist = distance_->compare(key_data_ + start * dimension_, query, dimension_);
        search_queue.insert(Neighbor(start, dist, false));
        visited.set(start);

        while (search_queue.has_unexpanded_node()) {
            auto cur_check_node = search_queue.closest_unexpanded();
            auto cur_id = cur_check_node.id;
            full_retset.push_back(cur_check_node);
            if (cur_id >= supply_nbrs.size()) continue;

            std::vector<uint32_t> nbrs;
            std::vector<uint32_t> old_nav_nbrs;
            {
                std::lock_guard<std::mutex> guard(key_locks_[cur_id]);
                nbrs = supply_nbrs[cur_id];
                old_nav_nbrs = key_nav_graph_[cur_id];
            }

            auto visit_neighbor = [&](uint32_t nbr) {
                if (nbr >= n_keys || nbr == tgt) return;
                if (visited.test(nbr)) return;
                visited.set(nbr);
                float nbr_dist = distance_->compare(key_data_ + nbr * dimension_, query, dimension_);
                search_queue.insert(Neighbor(nbr, nbr_dist, false));
            };

            for (uint32_t nbr : nbrs) {
                visit_neighbor(nbr);
            }
            for (uint32_t nbr : old_nav_nbrs) {
                visit_neighbor(nbr);
            }
        }
    };

    auto prune_navigation_search_candidates = [&](std::vector<Neighbor>& search_pool, uint32_t node,
                                                  std::vector<uint32_t>& pruned_list) {
        pruned_list.clear();
        if (search_pool.empty()) return;

        std::vector<uint32_t> candidates;
        candidates.reserve(search_pool.size());

        for (const auto& candidate : search_pool) {
            uint32_t id = candidate.id;
            if (id == node || id >= n_keys) continue;
            if (std::find(candidates.begin(), candidates.end(), id) != candidates.end()) continue;
            candidates.push_back(id);
        }

        prune_navigation_list(node, candidates, pruned_list);
    };

    auto supply_add_reverse = [&](uint32_t src_node) {
        if (src_node >= supply_nbrs.size()) return;
        uint32_t M_rev = M * 2;
        std::vector<uint32_t> nbrs;
        {
            std::lock_guard<std::mutex> guard(key_locks_[src_node]);
            nbrs = supply_nbrs[src_node];
        }

        for (uint32_t des : nbrs) {
            if (des >= supply_nbrs.size()) continue;
            bool need_prune = false;
            std::vector<uint32_t> candidates;
            {
                std::lock_guard<std::mutex> guard(key_locks_[des]);
                auto& des_nbrs = supply_nbrs[des];
                if (std::find(des_nbrs.begin(), des_nbrs.end(), src_node) != des_nbrs.end()) {
                    continue;
                }

                phase2_attempt.fetch_add(1);
                if (des_nbrs.size() < M_rev) {
                    des_nbrs.push_back(src_node);
                    phase2_accepted.fetch_add(1);
                } else {
                    need_prune = true;
                    candidates.reserve(des_nbrs.size() + 1);
                    candidates.insert(candidates.end(), des_nbrs.begin(), des_nbrs.end());
                    candidates.push_back(src_node);
                }
            }

            if (need_prune) {
                std::vector<uint32_t> pruned;
                prune_navigation_list(des, candidates, pruned);
                if (std::find(pruned.begin(), pruned.end(), src_node) != pruned.end()) {
                    phase2_accepted.fetch_add(1);
                }
                std::lock_guard<std::mutex> guard(key_locks_[des]);
                supply_nbrs[des] = std::move(pruned);
            }
        }
    };

    omp_set_num_threads(num_threads);
    CalculateKeyEp();
    std::vector<uint32_t> vis_order;
    std::vector<uint32_t> vis_order_query;
    vis_order.reserve(n_keys);
    vis_order_query.reserve(n_queries);
    for (uint32_t k = 0; k < n_keys; ++k) {
        vis_order.push_back(k);
    }
    for (uint32_t q = 0; q < n_queries; ++q) {
        vis_order_query.push_back(q);
    }

    std::cout << "  [Key] Phase 1: projection graph build" << std::endl;
    auto phase1_start = std::chrono::high_resolution_clock::now();
#pragma omp parallel for schedule(static, 100)
    for (uint32_t it_q = 0; it_q < n_queries; ++it_q) {
        uint32_t q = vis_order_query[it_q];
        const auto& nn_keys = nn_by_query[q];
        uint32_t count = std::min(M_sq, static_cast<uint32_t>(nn_keys.size()));
        if (count == 0) continue;

        uint32_t cur_tgt = nn_keys[0];
        if (cur_tgt >= n_keys) continue;

        std::vector<uint32_t> candidates;
        candidates.reserve(count);
        for (uint32_t idx = 0; idx < count; ++idx) {
            uint32_t nbr = nn_keys[idx];
            if (nbr == cur_tgt || nbr >= n_keys) continue;
            candidates.push_back(nbr);
        }

        std::vector<uint32_t> pruned;
        pruned.reserve(M * compaction_slack);
        prune_auxiliary_list(cur_tgt, candidates, pruned);

        {
            std::lock_guard<std::mutex> guard(key_locks_[cur_tgt]);
            key_aux_graph_[cur_tgt] = std::move(pruned);
        }
        projection_add_reverse(cur_tgt);
    }

    std::atomic<uint32_t> degree_cnt(0);
    std::atomic<uint32_t> zero_cnt(0);
#pragma omp parallel for schedule(static, 100)
    for (uint32_t i = 0; i < n_keys; ++i) {
        uint32_t node = vis_order[i];
        {
            std::lock_guard<std::mutex> guard(key_locks_[node]);
            if (key_aux_graph_[node].size() < M) {
                degree_cnt.fetch_add(1);
                if (key_aux_graph_[node].empty()) {
                    zero_cnt.fetch_add(1);
                }
            }
        }
        projection_add_reverse(node);
    }
    std::cout << "Warning: " << degree_cnt.load() << " nodes have less than M neighbors." << std::endl;
    std::cout << "Warning: " << zero_cnt.load() << " nodes have no neighbors." << std::endl;
    {
        double p1_rate = phase1_attempt.load() > 0 ? (100.0 * phase1_accepted.load() / phase1_attempt.load()) : 0.0;
        std::cout << "=== Phase 1 (Projection) Acceptance Rate ===" << std::endl;
        std::cout << "Phase 1: " << p1_rate << "% (" << phase1_accepted.load() << "/"
                  << phase1_attempt.load() << ")" << std::endl;
    }
    {
        double aux_degree_sum = 0.0;
        uint32_t aux_max_degree = 0;
        for (uint32_t i = 0; i < n_keys; ++i) {
            uint32_t deg = static_cast<uint32_t>(key_aux_graph_[i].size());
            aux_degree_sum += deg;
            aux_max_degree = std::max(aux_max_degree, deg);
        }
        std::cout << "Phase 1 auxiliary graph avg degree: " << aux_degree_sum / n_keys
                  << ", max: " << aux_max_degree << std::endl;
    }
    auto phase1_end = std::chrono::high_resolution_clock::now();
    auto phase1_sec = std::chrono::duration_cast<std::chrono::duration<double>>(phase1_end - phase1_start).count();
    std::cout << "Phase 1 time: " << phase1_sec << " seconds" << std::endl;

    if (enable_navigation_compaction == 0) {
        std::cout << "  [Key] Phase 2 skipped" << std::endl;
        CalculateKeyEp();
        return;
    }

    for (size_t i = 0; i < key_aux_graph_.size(); ++i) {
        std::lock_guard<std::mutex> guard(key_locks_[i]);
        supply_nbrs[i] = key_aux_graph_[i];
        supply_nbrs[i].reserve(M * 2 * compaction_slack);
    }

    std::cout << "  [Key] Phase 2: connectivity enhancement using auxiliary and existing navigation edges" << std::endl;
    auto phase2_start = std::chrono::high_resolution_clock::now();
#pragma omp parallel for schedule(dynamic, 2048)
    for (uint32_t i = 0; i < n_keys; ++i) {
        uint32_t k = vis_order[i];
        boost::dynamic_bitset<> visited(n_keys, false);
        std::vector<Neighbor> search_retset;
        search_retset.reserve(L);
        NeighborPriorityQueue search_pool;
        search_supply_graph_internal(search_pool, key_data_ + k * dimension_, k, visited, search_retset);

        std::vector<uint32_t> pruned;
        pruned.reserve(M * compaction_slack);
        prune_navigation_search_candidates(search_retset, k, pruned);
        {
            std::lock_guard<std::mutex> guard(key_locks_[k]);
            supply_nbrs[k] = std::move(pruned);
        }
        supply_add_reverse(k);
    }
    std::cout << "\nfinish connectivity enhancement" << std::endl;
    {
        double p2_rate = phase2_attempt.load() > 0 ? (100.0 * phase2_accepted.load() / phase2_attempt.load()) : 0.0;
        std::cout << "=== Phase 2 (Connectivity) Acceptance Rate ===" << std::endl;
        std::cout << "Phase 2: " << p2_rate << "% (" << phase2_accepted.load() << "/"
                  << phase2_attempt.load() << ")" << std::endl;
    }

#pragma omp parallel for schedule(dynamic, 2048)
    for (uint32_t i = 0; i < n_keys; ++i) {
        uint32_t node = vis_order[i];
        std::vector<uint32_t> supply_copy;
        {
            std::lock_guard<std::mutex> guard(key_locks_[node]);
            supply_copy = supply_nbrs[node];
        }
        if (supply_copy.size() <= M) continue;

        std::vector<uint32_t> candidates;
        candidates.reserve(supply_copy.size());
        for (uint32_t nbr : supply_copy) {
            if (nbr >= n_keys || nbr == node) continue;
            if (std::find(candidates.begin(), candidates.end(), nbr) != candidates.end()) continue;
            candidates.push_back(nbr);
        }

        std::vector<uint32_t> pruned;
        pruned.reserve(M * compaction_slack);
        prune_navigation_list(node, candidates, pruned);
        {
            std::lock_guard<std::mutex> guard(key_locks_[node]);
            supply_nbrs[node] = std::move(pruned);
        }
    }
    std::cout << "finish connectivity enhancement degree check" << std::endl;

#pragma omp parallel for schedule(dynamic, 100)
    for (uint32_t i = 0; i < n_keys; ++i) {
        std::vector<uint32_t> aux_copy;
        std::vector<uint32_t> supply_copy;
        {
            std::lock_guard<std::mutex> guard(key_locks_[i]);
            aux_copy = key_aux_graph_[i];
            supply_copy = supply_nbrs[i];
        }

        std::vector<uint32_t> nav_neighbors;
        nav_neighbors.reserve(M);
        for (uint32_t nbr : supply_copy) {
            if (nbr >= n_keys || nbr == i) continue;
            if (std::find(aux_copy.begin(), aux_copy.end(), nbr) != aux_copy.end()) continue;
            if (std::find(nav_neighbors.begin(), nav_neighbors.end(), nbr) != nav_neighbors.end()) continue;
            nav_neighbors.push_back(nbr);
        }

        {
            std::lock_guard<std::mutex> guard(key_locks_[i]);
            key_nav_graph_[i] = std::move(nav_neighbors);
        }
    }
    auto phase2_end = std::chrono::high_resolution_clock::now();
    auto phase2_sec = std::chrono::duration_cast<std::chrono::duration<double>>(phase2_end - phase2_start).count();
    std::cout << "Phase 2 time: " << phase2_sec << " seconds" << std::endl;

    float aux_avg_degree = 0.0f;
    float nav_avg_degree = 0.0f;
    uint32_t aux_max_degree = 0;
    uint32_t nav_max_degree = 0;
    for (uint32_t i = 0; i < n_keys; ++i) {
        uint32_t aux_deg = static_cast<uint32_t>(key_aux_graph_[i].size());
        uint32_t nav_deg = static_cast<uint32_t>(key_nav_graph_[i].size());
        aux_avg_degree += aux_deg;
        nav_avg_degree += nav_deg;
        aux_max_degree = std::max(aux_max_degree, aux_deg);
        nav_max_degree = std::max(nav_max_degree, nav_deg);
    }
    std::cout << "Key auxiliary graph avg degree: " << aux_avg_degree / n_keys
              << ", max: " << aux_max_degree << std::endl;
    std::cout << "Key navigation graph avg degree: " << nav_avg_degree / n_keys
              << ", max: " << nav_max_degree << std::endl;
    std::cout << "Key compacted graph avg degree: " << (aux_avg_degree + nav_avg_degree) / n_keys << std::endl;

    CalculateKeyEp();
    std::cout << "Key EP: " << key_ep_ << std::endl;
}

}  // namespace efanna2e
