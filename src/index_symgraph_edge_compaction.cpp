#include "index_symgraph_common.h"

namespace efanna2e {

void IndexSymGraph::EdgeCompactionWithQ2K(const Parameters& parameters) {
    uint32_t n_keys = num_keys_.load();
    uint32_t n_queries = num_queries_.load();
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");
    uint32_t M = parameters.Get<uint32_t>("M");
    uint32_t L = GetOptionalParameter<uint32_t>(parameters, "L_edge_compaction",
                                               parameters.Get<uint32_t>("L"));
    uint32_t M_sq = GetOptionalParameter<uint32_t>(parameters, "M_sq", M_bridge);
    uint32_t enable_navigation = GetOptionalParameter<uint32_t>(parameters, "enable_navigation_compaction", 1);
    uint32_t num_threads = GetOptionalParameter<uint32_t>(parameters, "num_threads", 1);

    if (n_keys == 0 || n_queries == 0) {
        std::cout << "  [Key] Skip edge compaction due to empty data" << std::endl;
        return;
    }
    if (key_data_ == nullptr || query_data_ == nullptr) {
        throw std::runtime_error("Key/query data must be set before edge compaction.");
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

    std::cout << "\n========================================" << std::endl;
    std::cout << "Edge Compaction" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Keys: " << n_keys << ", Queries: " << n_queries << std::endl;
    std::cout << "M_sq: " << M_sq << ", M: " << M << ", L: " << L << std::endl;
    auto compaction_start = std::chrono::high_resolution_clock::now();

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

    uint32_t effective_queries = std::min(n_queries, static_cast<uint32_t>(nn_by_query.size()));
    key_aux_graph_.assign(n_keys, {});
    if (enable_navigation == 0) {
        if (key_nav_graph_.size() != n_keys) {
            key_nav_graph_.resize(n_keys);
        }
    } else {
        key_nav_graph_.assign(n_keys, {});
    }

    std::vector<std::vector<uint32_t>> working_neighbors(n_keys);
    const uint32_t edge_slack = 2;

    auto prune_auxiliary_reverse_candidates = [&](uint32_t src_node, std::vector<uint32_t>& pruned_list) {
        std::vector<Neighbor> prune_queue;
        prune_queue.reserve(pruned_list.size());
        for (auto id : pruned_list) {
            float dist = distance_->compare(key_data_ + dimension_ * src_node,
                                            key_data_ + dimension_ * id, dimension_);
            Neighbor nn(id, dist, false);
            if (std::find(prune_queue.begin(), prune_queue.end(), nn) == prune_queue.end()) {
                prune_queue.push_back(nn);
            }
        }
        if (prune_queue.empty()) {
            pruned_list.clear();
            return;
        }

        std::sort(prune_queue.begin(), prune_queue.end());
        std::vector<uint32_t> result;
        result.reserve(M * edge_slack);
        uint32_t start = 0;
        if (prune_queue[start].id == src_node) {
            start++;
        }
        if (start >= prune_queue.size()) {
            pruned_list.clear();
            return;
        }

        result.push_back(prune_queue[start].id);
        while (result.size() < M && (++start) < prune_queue.size()) {
            auto& p = prune_queue[start];
            bool occlude = false;
            for (size_t i = 0; i < result.size(); ++i) {
                if (p.id == result[i]) {
                    occlude = true;
                    break;
                }
                float djk = distance_->compare(key_data_ + dimension_ * p.id,
                                               key_data_ + dimension_ * result[i], dimension_);
                if (djk < p.distance) {
                    occlude = true;
                    break;
                }
            }
            if (!occlude && p.id != src_node) {
                result.push_back(p.id);
            }
        }

        start = 0;
        while (result.size() < M && (++start) < prune_queue.size()) {
            auto& p = prune_queue[start];
            bool occlude = false;
            for (size_t i = 0; i < result.size(); ++i) {
                if (p.id == result[i]) {
                    occlude = true;
                    break;
                }
                float djk = distance_->compare(key_data_ + dimension_ * p.id,
                                               key_data_ + dimension_ * result[i], dimension_);
                if (1.0 * djk < p.distance) {
                    occlude = true;
                    break;
                }
            }
            if (!occlude && p.id != src_node &&
                std::find(result.begin(), result.end(), p.id) == result.end()) {
                result.push_back(p.id);
            }
        }

        for (size_t i = 0; i < pruned_list.size() && result.size() < M; ++i) {
            if (std::find(result.begin(), result.end(), pruned_list[i]) == result.end()) {
                result.push_back(pruned_list[i]);
            }
        }
        pruned_list = result;
    };

    auto prune_navigation_reverse_candidates = [&](uint32_t src_node,
                                                            std::vector<uint32_t>& pruned_list) {
        std::vector<Neighbor> prune_queue;
        prune_queue.reserve(pruned_list.size());
        for (auto id : pruned_list) {
            float dist = distance_->compare(key_data_ + dimension_ * src_node,
                                            key_data_ + dimension_ * id, dimension_);
            Neighbor nn(id, dist, false);
            if (std::find(prune_queue.begin(), prune_queue.end(), nn) == prune_queue.end()) {
                prune_queue.push_back(nn);
            }
        }
        if (prune_queue.empty()) {
            pruned_list.clear();
            return;
        }

        std::sort(prune_queue.begin(), prune_queue.end());
        std::vector<uint32_t> result;
        result.reserve(M * edge_slack);
        uint32_t start = 0;
        if (prune_queue[start].id == src_node) {
            start++;
        }
        if (start >= prune_queue.size()) {
            pruned_list.clear();
            return;
        }

        result.push_back(prune_queue[start].id);
        while (result.size() < M && (++start) < prune_queue.size()) {
            auto& p = prune_queue[start];
            bool occlude = false;
            for (size_t i = 0; i < result.size(); ++i) {
                if (p.id == result[i]) {
                    occlude = true;
                    break;
                }
                float djk = distance_->compare(key_data_ + dimension_ * p.id,
                                               key_data_ + dimension_ * result[i], dimension_);
                if (djk < p.distance) {
                    occlude = true;
                    break;
                }
            }
            if (!occlude && p.id != src_node) {
                result.push_back(p.id);
            }
        }

        start = 0;
        while (result.size() < M && (++start) < prune_queue.size()) {
            auto& p = prune_queue[start];
            bool occlude = false;
            for (size_t i = 0; i < result.size(); ++i) {
                if (p.id == result[i]) {
                    occlude = true;
                    break;
                }
                float djk = distance_->compare(key_data_ + dimension_ * p.id,
                                               key_data_ + dimension_ * result[i], dimension_);
                if (1.0 * djk < p.distance) {
                    occlude = true;
                    break;
                }
            }
            if (!occlude && p.id != src_node &&
                std::find(result.begin(), result.end(), p.id) == result.end()) {
                result.push_back(p.id);
            }
        }
        pruned_list = result;
    };

    auto add_auxiliary_reverse_edges = [&](uint32_t src_node) {
        auto& nbrs = key_aux_graph_[src_node];
        for (auto des : nbrs) {
            if (des >= key_aux_graph_.size()) continue;
            bool need_prune = false;
            {
                std::lock_guard<std::mutex> guard(key_locks_[des]);
                auto& des_nbrs = key_aux_graph_[des];
                if (std::find(des_nbrs.begin(), des_nbrs.end(), src_node) == des_nbrs.end()) {
                    if (des_nbrs.size() < M) {
                        des_nbrs.push_back(src_node);
                    } else {
                        need_prune = true;
                    }
                } else {
                    continue;
                }
            }
            if (need_prune) {
                std::vector<uint32_t> copy_vec;
                copy_vec.reserve(M * edge_slack);
                {
                    std::lock_guard<std::mutex> guard(key_locks_[des]);
                    auto& des_nbrs = key_aux_graph_[des];
                    for (auto id : des_nbrs) {
                        copy_vec.push_back(id);
                    }
                }
                copy_vec.push_back(src_node);
                prune_auxiliary_reverse_candidates(des, copy_vec);
                std::lock_guard<std::mutex> guard(key_locks_[des]);
                key_aux_graph_[des] = copy_vec;
            }
        }
    };

    auto prune_anchor_candidates = [&](std::vector<Neighbor>& search_pool, uint32_t target_key,
                                            std::vector<uint32_t>& pruned_list) {
        std::vector<Neighbor> candidate_pool;
        std::vector<uint32_t> candidate_ids;
        for (auto& b_node : search_pool) {
            if (std::find(candidate_ids.begin(), candidate_ids.end(), b_node.id) == candidate_ids.end()) {
                if (b_node.id == target_key) {
                    continue;
                }
                candidate_pool.push_back(b_node);
                candidate_ids.push_back(b_node.id);
            }
        }
        if (candidate_pool.empty()) {
            pruned_list.clear();
            return;
        }

        std::sort(candidate_pool.begin(), candidate_pool.end());
        std::vector<uint32_t> result;
        result.reserve(M * edge_slack);
        uint32_t start = 0;
        result.push_back(candidate_pool[start].id);

        while (result.size() < M && (++start) < candidate_pool.size()) {
            auto& p = candidate_pool[start];
            bool occlude = false;
            for (size_t t = 0; t < result.size(); ++t) {
                if (p.id == result[t]) {
                    occlude = true;
                    break;
                }
                float djk = distance_->compare(key_data_ + dimension_ * p.id,
                                               key_data_ + dimension_ * result[t], dimension_);
                if (djk < p.distance) {
                    occlude = true;
                    break;
                }
            }
            if (!occlude && p.id != target_key) {
                result.push_back(p.id);
            }
        }

        start = 0;
        while (result.size() < M && (++start) < search_pool.size()) {
            auto& p = search_pool[start];
            if (std::find(result.begin(), result.end(), p.id) != result.end()) {
                continue;
            }
            bool occlude = false;
            for (size_t t = 0; t < result.size(); ++t) {
                if (p.id == result[t]) {
                    occlude = true;
                    break;
                }
                float djk = distance_->compare(key_data_ + dimension_ * p.id,
                                               key_data_ + dimension_ * result[t], dimension_);
                if (1.0 * djk < p.distance) {
                    occlude = true;
                    break;
                }
            }
            if (!occlude && p.id != target_key &&
                std::find(result.begin(), result.end(), p.id) == result.end()) {
                result.push_back(p.id);
            }
        }

        for (size_t i = 1; i < candidate_pool.size() && result.size() < M; ++i) {
            if (std::find(result.begin(), result.end(), candidate_pool[i].id) == result.end() &&
                candidate_pool[i].id != target_key) {
                result.push_back(candidate_pool[i].id);
            }
        }
        pruned_list = result;
    };

    auto search_auxiliary_working_graph = [&](NeighborPriorityQueue& search_queue, const float* query,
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
            if (cur_id >= working_neighbors.size()) continue;

            for (auto nbr : working_neighbors[cur_id]) {
                if (nbr >= n_keys || visited.test(nbr) || nbr == tgt) {
                    continue;
                }
                visited.set(nbr);
                float nbr_dist = distance_->compare(key_data_ + nbr * dimension_, query, dimension_);
                search_queue.insert(Neighbor(nbr, nbr_dist, false));
            }
        }
    };

    auto prune_navigation_search_candidates = [&](std::vector<Neighbor>& search_pool, uint32_t qid,
                                                       std::vector<uint32_t>& pruned_list) {
        if (search_pool.empty()) {
            pruned_list.clear();
            return;
        }
        std::sort(search_pool.begin(), search_pool.end());
        std::vector<uint32_t> result;
        result.reserve(M * edge_slack);
        uint32_t start = 0;
        if (search_pool[start].id == qid) {
            start++;
        }
        if (start >= search_pool.size()) {
            pruned_list.clear();
            return;
        }

        auto& src_nbrs = key_aux_graph_[qid];
        while (start < search_pool.size() &&
               std::find(src_nbrs.begin(), src_nbrs.end(), search_pool[start].id) != src_nbrs.end()) {
            ++start;
        }
        if (start >= search_pool.size()) {
            pruned_list.clear();
            return;
        }

        result.push_back(search_pool[start].id);
        while (result.size() < M && (++start) < search_pool.size()) {
            auto& p = search_pool[start];
            bool occlude = false;
            for (size_t t = 0; t < result.size(); ++t) {
                if (p.id == result[t]) {
                    occlude = true;
                    break;
                }
                float djk = distance_->compare(key_data_ + dimension_ * p.id,
                                               key_data_ + dimension_ * result[t], dimension_);
                if (djk < p.distance) {
                    occlude = true;
                    break;
                }
            }
            if (!occlude && p.id != qid) {
                result.push_back(p.id);
            }
        }

        start = 0;
        while (result.size() < M && (++start) < search_pool.size()) {
            auto& p = search_pool[start];
            bool occlude = false;
            for (size_t t = 0; t < result.size(); ++t) {
                if (p.id == result[t]) {
                    occlude = true;
                    break;
                }
                float djk = distance_->compare(key_data_ + dimension_ * p.id,
                                               key_data_ + dimension_ * result[t], dimension_);
                if (1.0 * djk < p.distance) {
                    occlude = true;
                    break;
                }
            }
            if (!occlude && p.id != qid &&
                std::find(result.begin(), result.end(), p.id) == result.end()) {
                result.push_back(p.id);
            }
        }
        pruned_list = result;
    };

    auto prune_existing_navigation_candidates = [&](uint32_t tgt_node, std::vector<uint32_t>& candidates) {
        if (candidates.empty()) return;
        std::vector<std::pair<float, uint32_t>> candidates_with_dist;
        candidates_with_dist.reserve(candidates.size());
        std::unordered_set<uint32_t> seen;
        for (uint32_t c : candidates) {
            if (c != tgt_node && seen.find(c) == seen.end()) {
                float dist = distance_->compare(key_data_ + tgt_node * dimension_,
                                                key_data_ + c * dimension_, dimension_);
                candidates_with_dist.push_back({dist, c});
                seen.insert(c);
            }
        }
        if (candidates_with_dist.empty()) {
            candidates.clear();
            return;
        }

        std::sort(candidates_with_dist.begin(), candidates_with_dist.end());
        std::vector<uint32_t> result;
        result.reserve(M);
        result.push_back(candidates_with_dist[0].second);

        for (size_t i = 1; i < candidates_with_dist.size() && result.size() < M; ++i) {
            float p_dist = candidates_with_dist[i].first;
            uint32_t p_id = candidates_with_dist[i].second;
            bool occlude = false;
            for (size_t t = 0; t < result.size(); ++t) {
                float djk = distance_->compare(key_data_ + p_id * dimension_,
                                               key_data_ + result[t] * dimension_, dimension_);
                if (djk < p_dist) {
                    occlude = true;
                    break;
                }
            }
            if (!occlude) {
                result.push_back(p_id);
            }
        }

        for (size_t i = 1; i < candidates_with_dist.size() && result.size() < M; ++i) {
            uint32_t c_id = candidates_with_dist[i].second;
            if (std::find(result.begin(), result.end(), c_id) == result.end()) {
                result.push_back(c_id);
            }
        }
        candidates = result;
    };

    auto add_navigation_reverse_edges = [&](uint32_t src_node) {
        uint32_t M_rev = M * 2;
        auto& nbrs = working_neighbors[src_node];
        for (auto des : nbrs) {
            if (des >= working_neighbors.size()) continue;
            bool need_prune = false;
            {
                std::lock_guard<std::mutex> guard(key_locks_[des]);
                auto& des_nbrs = working_neighbors[des];
                if (std::find(des_nbrs.begin(), des_nbrs.end(), src_node) == des_nbrs.end()) {
                    if (des_nbrs.size() < M_rev) {
                        des_nbrs.push_back(src_node);
                    } else {
                        need_prune = true;
                    }
                } else {
                    continue;
                }
            }
            if (need_prune) {
                std::vector<uint32_t> copy_vec;
                copy_vec.reserve(M_rev * edge_slack);
                {
                    std::lock_guard<std::mutex> guard(key_locks_[des]);
                    auto& des_nbrs = working_neighbors[des];
                    for (auto id : des_nbrs) {
                        copy_vec.push_back(id);
                    }
                }
                copy_vec.push_back(src_node);
                prune_navigation_reverse_candidates(des, copy_vec);
                std::lock_guard<std::mutex> guard(key_locks_[des]);
                working_neighbors[des] = copy_vec;
            }
        }
    };

    omp_set_num_threads(num_threads);
    CalculateKeyEp();

    std::vector<uint32_t> vis_order;
    std::vector<uint32_t> vis_order_query;
    vis_order.reserve(n_keys);
    vis_order_query.reserve(n_queries);
    for (uint32_t i = 0; i < n_keys; ++i) {
        vis_order.push_back(i);
    }
    for (uint32_t i = 0; i < n_queries; ++i) {
        vis_order_query.push_back(i);
    }

#pragma omp parallel for schedule(static, 100)
    for (uint32_t it_q = 0; it_q < effective_queries; ++it_q) {
        uint32_t q = vis_order_query[it_q];
        const auto& nn_keys = nn_by_query[q];
        uint32_t count = std::min(M_sq, static_cast<uint32_t>(nn_keys.size()));
        if (count == 0) continue;
        uint32_t cur_tgt = nn_keys[0];
        if (cur_tgt >= n_keys) continue;

        std::vector<Neighbor> full_retset;
        full_retset.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            if (nn_keys[i] == cur_tgt || nn_keys[i] >= n_keys) {
                continue;
            }
            float dist = distance_->compare(key_data_ + dimension_ * nn_keys[i],
                                            key_data_ + dimension_ * cur_tgt, dimension_);
            full_retset.push_back(Neighbor(nn_keys[i], dist, false));
        }

        std::vector<uint32_t> pruned_list;
        pruned_list.reserve(M * edge_slack);
        prune_anchor_candidates(full_retset, cur_tgt, pruned_list);
        {
            std::lock_guard<std::mutex> guard(key_locks_[cur_tgt]);
            key_aux_graph_[cur_tgt] = pruned_list;
        }
        add_auxiliary_reverse_edges(cur_tgt);
    }

#pragma omp parallel for schedule(static, 100)
    for (uint32_t i = 0; i < vis_order.size(); ++i) {
        uint32_t node = vis_order[i];
        add_auxiliary_reverse_edges(node);
    }

    if (enable_navigation == 0) {
#pragma omp parallel for schedule(dynamic, 256)
        for (uint32_t i = 0; i < n_keys; ++i) {
            std::vector<uint32_t> aux_copy;
            std::vector<uint32_t> nav_copy;
            {
                std::lock_guard<std::mutex> guard(key_locks_[i]);
                aux_copy = key_aux_graph_[i];
                nav_copy = key_nav_graph_[i];
            }
            if (nav_copy.empty()) continue;
            if (!aux_copy.empty()) {
                nav_copy.erase(std::remove_if(nav_copy.begin(), nav_copy.end(),
                                              [&](uint32_t nbr) {
                                                  return std::find(aux_copy.begin(), aux_copy.end(), nbr) != aux_copy.end();
                                              }),
                               nav_copy.end());
            }
            if (!nav_copy.empty()) {
                prune_existing_navigation_candidates(i, nav_copy);
            }
            std::lock_guard<std::mutex> guard(key_locks_[i]);
            key_nav_graph_[i] = std::move(nav_copy);
        }
    } else {
        for (size_t i = 0; i < key_aux_graph_.size(); ++i) {
            working_neighbors[i] = key_aux_graph_[i];
            working_neighbors[i].reserve(M * 2 * edge_slack);
        }

#pragma omp parallel for schedule(dynamic, 2048)
        for (uint32_t i = 0; i < n_keys; ++i) {
            uint32_t node = vis_order[i];
            boost::dynamic_bitset<> visited(n_keys, false);
            std::vector<Neighbor> full_retset;
            full_retset.reserve(L);
            NeighborPriorityQueue search_pool;
            search_auxiliary_working_graph(search_pool, key_data_ + dimension_ * node, node,
                                             visited, full_retset);

            std::vector<uint32_t> pruned_list;
            pruned_list.reserve(M * edge_slack);
            for (unsigned j = 0; j < full_retset.size(); ++j) {
                if (full_retset[j].id == node) {
                    full_retset.erase(full_retset.begin() + j);
                    --j;
                }
            }
            prune_navigation_search_candidates(full_retset, node, pruned_list);
            {
                std::lock_guard<std::mutex> guard(key_locks_[node]);
                working_neighbors[node] = pruned_list;
            }
            add_navigation_reverse_edges(node);
        }

#pragma omp parallel for schedule(dynamic, 2048)
        for (uint32_t i = 0; i < n_keys; ++i) {
            uint32_t node = vis_order[i];
            if (working_neighbors[node].size() > M) {
                std::vector<Neighbor> full_retset;
                full_retset.reserve(working_neighbors[node].size());
                std::unordered_set<uint32_t> visited;
                for (auto id : working_neighbors[node]) {
                    if (visited.find(id) != visited.end()) {
                        continue;
                    }
                    float dist = distance_->compare(key_data_ + dimension_ * id,
                                                    key_data_ + dimension_ * node, dimension_);
                    visited.insert(id);
                    full_retset.push_back(Neighbor(id, dist, false));
                }
                std::vector<uint32_t> prune_list;
                prune_list.reserve(M * edge_slack);
                prune_navigation_search_candidates(full_retset, node, prune_list);
                {
                    std::lock_guard<std::mutex> guard(key_locks_[node]);
                    working_neighbors[node] = prune_list;
                }
            }
        }
#pragma omp parallel for schedule(dynamic, 100)
        for (uint32_t i = 0; i < n_keys; ++i) {
            std::vector<uint32_t> nav_neighbors;
            nav_neighbors.reserve(M);
            for (auto nbr : working_neighbors[i]) {
                if (nav_neighbors.size() >= M * 2) {
                    break;
                }
                if (std::find(key_aux_graph_[i].begin(), key_aux_graph_[i].end(), nbr) == key_aux_graph_[i].end()) {
                    nav_neighbors.push_back(nbr);
                }
            }
            std::lock_guard<std::mutex> guard(key_locks_[i]);
            key_nav_graph_[i] = std::move(nav_neighbors);
        }

    }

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
    auto compaction_end = std::chrono::high_resolution_clock::now();
    auto compaction_sec = std::chrono::duration_cast<std::chrono::duration<double>>(
        compaction_end - compaction_start).count();
    std::cout << "Edge compaction time: " << compaction_sec << " seconds" << std::endl;
    std::cout << "Key auxiliary graph avg degree: " << aux_avg_degree / n_keys
              << ", max: " << aux_max_degree << std::endl;
    std::cout << "Key navigation graph avg degree: " << nav_avg_degree / n_keys
              << ", max: " << nav_max_degree << std::endl;
    std::cout << "Key total graph avg degree: " << (aux_avg_degree + nav_avg_degree) / n_keys << std::endl;

    CalculateKeyEp();
    std::cout << "Key EP: " << key_ep_ << std::endl;
}

}  // namespace efanna2e
