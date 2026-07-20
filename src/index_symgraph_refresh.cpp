#include "index_symgraph_common.h"

namespace efanna2e {

void IndexSymGraph::RefreshKeyGraphWithQ2K(const Parameters& parameters) {
    InvalidateSearchGraphFastPath();
    uint32_t n_keys = num_keys_.load();
    uint32_t n_queries = num_queries_.load();
    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");
    uint32_t M_sq = GetOptionalParameter<uint32_t>(parameters, "M_sq", M_bridge);
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");
    uint32_t L_pjpq = GetOptionalParameter<uint32_t>(parameters, "L_rebuild",
                                                     parameters.Get<uint32_t>("L_pjpq"));
    uint32_t enable_phase2 = GetOptionalParameter<uint32_t>(parameters, "roar_phase2", 1);

    if (n_keys == 0 || n_queries == 0) {
        std::cout << "  [Key] Skip q2k-driven refresh due to empty data" << std::endl;
        return;
    }
    if (key_data_ == nullptr || query_data_ == nullptr) {
        throw std::runtime_error("Key/query data must be set before q2k-driven key graph refresh.");
    }
    if (q2k_bridge_.size() < n_queries) {
        throw std::runtime_error("q2k_bridge is not loaded or has insufficient size.");
    }

    Parameters refresh_params = parameters;
    refresh_params.Set<uint32_t>("L_pjpq", L_pjpq);

    std::cout << "  [Key] Q2K-driven refresh" << std::endl;
    std::cout << "  Keys: " << n_keys << ", Queries: " << n_queries
              << ", M_sq: " << M_sq << ", M_pjbp: " << M_pjbp
              << ", L_pjpq: " << L_pjpq << std::endl;

#pragma omp parallel for schedule(dynamic, 2048)
    for (uint32_t k = 0; k < n_keys; ++k) {
        std::lock_guard<std::mutex> guard(key_locks_[k]);
        key_aux_graph_[k].clear();
        key_nav_graph_[k].clear();
    }

    std::cout << "  [Key] Phase 1: refreshing auxiliary neighbors from stored q2k anchors" << std::endl;
#pragma omp parallel for schedule(dynamic, 128)
    for (uint32_t q = 0; q < n_queries; ++q) {
        std::vector<std::pair<float, uint32_t>> q2k_copy;
        {
            std::lock_guard<std::mutex> guard(q2k_bridge_locks_[q]);
            q2k_copy = q2k_bridge_[q];
        }
        if (q2k_copy.empty()) continue;

        if (q2k_copy.size() > M_sq) {
            q2k_copy.resize(M_sq);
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
            PruneAuxiliary(candidates, cur_tgt, key_data_, query_data_, k2q_bridge_, refresh_params, pruned);
        }

        {
            std::lock_guard<std::mutex> guard(key_locks_[cur_tgt]);
            key_aux_graph_[cur_tgt] = pruned;
        }
    }

    std::cout << "  [Key] Adding reverse links for Phase 1" << std::endl;
#pragma omp parallel for schedule(dynamic, 256)
    for (uint32_t k = 0; k < n_keys; ++k) {
        KeyAuxAddReverse(k, refresh_params);
    }

    std::cout << "  [Key] Enforcing auxiliary degree cap" << std::endl;
#pragma omp parallel for schedule(dynamic, 256)
    for (uint32_t k = 0; k < n_keys; ++k) {
        std::vector<uint32_t> nbr_copy;
        {
            std::lock_guard<std::mutex> guard(key_locks_[k]);
            nbr_copy = key_aux_graph_[k];
        }
        if (nbr_copy.size() <= M_pjbp) continue;

        std::vector<uint32_t> candidates;
        candidates.reserve(nbr_copy.size());
        for (uint32_t nbr : nbr_copy) {
            if (nbr >= n_keys) continue;
            candidates.push_back(nbr);
        }

        std::vector<uint32_t> pruned;
        PruneAuxiliary(candidates, k, key_data_, query_data_, k2q_bridge_, refresh_params, pruned);

        {
            std::lock_guard<std::mutex> guard(key_locks_[k]);
            key_aux_graph_[k] = pruned;
        }
    }

    if (enable_phase2 == 0) {
        std::cout << "  [Key] Phase 2 skipped (roar_phase2=0)" << std::endl;
        CalculateKeyEp();
        BuildSearchGraphFastPath();
        return;
    }

    std::cout << "  [Key] Phase 2: navigation enhancement" << std::endl;
    std::vector<std::vector<uint32_t>> new_nav(n_keys);

#pragma omp parallel for schedule(dynamic, 128)
    for (uint32_t k = 0; k < n_keys; ++k) {
        boost::dynamic_bitset<> visited(n_keys, false);
        std::vector<Neighbor> search_retset;
        search_retset.reserve(L_pjpq);
        NeighborPriorityQueue search_pool;
        SearchKeyGraphInternal(search_pool, key_data_ + k * dimension_, k, refresh_params, visited, search_retset);

        std::vector<uint32_t> filtered;
        filtered.reserve(search_retset.size());
        for (auto& n : search_retset) {
            if (n.id == k) continue;
            filtered.push_back(n.id);
        }

        std::vector<uint32_t> pruned;
        if (!filtered.empty()) {
            PruneNavigation(filtered, k, key_data_, refresh_params, pruned);
        }
        new_nav[k] = std::move(pruned);
    }

#pragma omp parallel for schedule(dynamic, 128)
    for (uint32_t k = 0; k < n_keys; ++k) {
        std::vector<uint32_t> filtered;
        filtered.reserve(M_pjbp);

        std::vector<uint32_t> aux_copy;
        {
            std::lock_guard<std::mutex> guard(key_locks_[k]);
            aux_copy = key_aux_graph_[k];
        }

        for (uint32_t nbr : new_nav[k]) {
            if (nbr >= n_keys) continue;
            if (std::find(aux_copy.begin(), aux_copy.end(), nbr) != aux_copy.end()) continue;
            if (std::find(filtered.begin(), filtered.end(), nbr) != filtered.end()) continue;
            filtered.push_back(nbr);
            if (filtered.size() >= M_pjbp) break;
        }

        {
            std::lock_guard<std::mutex> guard(key_locks_[k]);
            key_nav_graph_[k] = filtered;
        }
        KeyNavigationAddReverse(k, refresh_params);
    }

    CalculateKeyEp();
    BuildSearchGraphFastPath();
}

}  // namespace efanna2e
