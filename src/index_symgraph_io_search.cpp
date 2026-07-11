#include "index_symgraph_common.h"

namespace efanna2e {
void IndexSymGraph::BuildSearchGraphFastPath() {
    uint32_t n_keys = num_keys_.load();
    search_graph_offsets_.assign(static_cast<size_t>(n_keys) + 1, 0);

    uint64_t total_edges = 0;
    for (uint32_t i = 0; i < n_keys; ++i) {
        total_edges += key_modal_graph_[i].size();
        total_edges += key_connect_graph_[i].size();
        search_graph_offsets_[static_cast<size_t>(i) + 1] = static_cast<uint32_t>(total_edges);
    }

    search_graph_neighbors_.resize(static_cast<size_t>(total_edges));
    uint32_t* out = search_graph_neighbors_.data();
    for (uint32_t i = 0; i < n_keys; ++i) {
        if (!key_modal_graph_[i].empty()) {
            std::memcpy(out, key_modal_graph_[i].data(), key_modal_graph_[i].size() * sizeof(uint32_t));
            out += key_modal_graph_[i].size();
        }
        if (!key_connect_graph_[i].empty()) {
            std::memcpy(out, key_connect_graph_[i].data(), key_connect_graph_[i].size() * sizeof(uint32_t));
            out += key_connect_graph_[i].size();
        }
    }

    search_graph_fast_path_enabled_ = true;
}

void IndexSymGraph::InvalidateSearchGraphFastPath() {
    if (!search_graph_fast_path_enabled_ && search_graph_offsets_.empty() && search_graph_neighbors_.empty()) {
        return;
    }
    search_graph_fast_path_enabled_ = false;
    search_graph_offsets_.clear();
    search_graph_neighbors_.clear();
}

std::pair<uint32_t, uint32_t> IndexSymGraph::SearchKey(const float* query, size_t k, size_t& qid,
                                                       const Parameters& parameters, unsigned* indices,
                                                       std::vector<float>& res_dists) {
    uint32_t L_pq = parameters.Get<uint32_t>("L_pq");
    uint32_t search_prefetch_len = parameters.Get<uint32_t>("search_prefetch_len");
    uint32_t search_entry_prefetch_lines = parameters.Get<uint32_t>("search_entry_prefetch_lines");
    uint32_t search_current_graph_prefetch_lines = parameters.Get<uint32_t>("search_current_graph_prefetch_lines");
    uint32_t search_vector_prefetch_lines = parameters.Get<uint32_t>("search_vector_prefetch_lines");
    uint32_t search_graph_prefetch_lines = parameters.Get<uint32_t>("search_graph_prefetch_lines");
    uint32_t search_next_vector_prefetch_lines = parameters.Get<uint32_t>("search_next_vector_prefetch_lines");
    NeighborPriorityQueue search_queue(L_pq);

    // Normalize query if index data was normalized (for IP/COSINE distance)
    std::vector<float> normalized_query;
    const float* query_ptr = query;
    if (need_normalize) {
        normalized_query.resize(dimension_);
        float norm = 0.0f;
        for (size_t i = 0; i < dimension_; ++i) {
            norm += query[i] * query[i];
        }
        norm = std::sqrt(norm);
        if (norm > 1e-8f) {
            for (size_t i = 0; i < dimension_; ++i) {
                normalized_query[i] = query[i] / norm;
            }
        } else {
            std::copy(query, query + dimension_, normalized_query.begin());
        }
        query_ptr = normalized_query.data();
    }

    VisitedList* vl = visited_list_pool_->getFreeVisitedList();
    vl_type* visited_array = vl->mass;
    vl_type visited_array_tag = vl->curV;

    // Start from entry point
    if (search_entry_prefetch_lines > 0) {
        prefetch_lines_t0(reinterpret_cast<const char*>(key_data_ + static_cast<size_t>(key_ep_) * dimension_),
                          static_cast<int32_t>(search_entry_prefetch_lines));
    }
    float distance = distance_->compare(key_data_ + key_ep_ * dimension_, query_ptr, dimension_);
    search_queue.insert({key_ep_, distance, false});

    uint32_t cmps = 0;
    uint32_t hops = 0;

    while (search_queue.has_unexpanded_node()) {
        auto cur_check_node = search_queue.closest_unexpanded();
        auto cur_id = cur_check_node.id;
        const uint32_t* cur_nbrs = nullptr;
        size_t cur_size = 0;
        std::vector<uint32_t> merged_nbrs;

        if (search_graph_fast_path_enabled_ && cur_id + 1 < search_graph_offsets_.size()) {
            uint32_t offset = search_graph_offsets_[cur_id];
            uint32_t next_offset = search_graph_offsets_[cur_id + 1];
            cur_nbrs = search_graph_neighbors_.data() + offset;
            cur_size = next_offset - offset;
        } else {
            {
                std::lock_guard<std::mutex> guard(key_locks_[cur_id]);
                merged_nbrs = key_modal_graph_[cur_id];
                merged_nbrs.insert(merged_nbrs.end(), key_connect_graph_[cur_id].begin(),
                                   key_connect_graph_[cur_id].end());
            }
            cur_nbrs = merged_nbrs.data();
            cur_size = merged_nbrs.size();
        }

        ++hops;

        if (search_graph_fast_path_enabled_ && cur_size > 0 && search_current_graph_prefetch_lines > 0) {
            prefetch_lines_t0(reinterpret_cast<const char*>(cur_nbrs),
                              static_cast<int32_t>(search_current_graph_prefetch_lines));
        }

        size_t initial_prefetch = std::min(cur_size, static_cast<size_t>(search_prefetch_len));
        for (size_t i = 0; i < initial_prefetch; ++i) {
            uint32_t pref_id = *(cur_nbrs + i);
            _mm_prefetch(reinterpret_cast<const char*>(visited_array + pref_id), _MM_HINT_T0);
            if (search_vector_prefetch_lines > 0) {
                prefetch_lines_t1(reinterpret_cast<const char*>(key_data_ + static_cast<size_t>(pref_id) * dimension_),
                                  static_cast<int32_t>(search_vector_prefetch_lines));
            }
        }

        for (size_t j = 0; j < cur_size; ++j) {
            uint32_t nbr = *(cur_nbrs + j);

            if (j + search_prefetch_len < cur_size) {
                uint32_t pref_id = *(cur_nbrs + j + search_prefetch_len);
                _mm_prefetch(reinterpret_cast<const char*>(visited_array + pref_id), _MM_HINT_T0);
                if (search_vector_prefetch_lines > 0) {
                    prefetch_lines_t1(reinterpret_cast<const char*>(key_data_ + static_cast<size_t>(pref_id) * dimension_),
                                      static_cast<int32_t>(search_vector_prefetch_lines));
                }
            }

            if (visited_array[nbr] != visited_array_tag) {
                visited_array[nbr] = visited_array_tag;
                float dist = distance_->compare(key_data_ + nbr * dimension_, query_ptr, dimension_);
                ++cmps;
                search_queue.insert({nbr, dist, false});
            }

            if (search_graph_fast_path_enabled_ && search_graph_prefetch_lines > 0 &&
                j + search_graph_prefetch_lines >= cur_size && search_queue.has_unexpanded_node()) {
                unsigned next_id = search_queue.next_unexpanded_id();
                if (next_id != static_cast<unsigned>(-1) && static_cast<size_t>(next_id) + 1 < search_graph_offsets_.size()) {
                    uint32_t next_offset = search_graph_offsets_[next_id];
                    const uint32_t* next_nbrs = search_graph_neighbors_.data() + next_offset;
                    prefetch_lines_t1(reinterpret_cast<const char*>(next_nbrs),
                                      static_cast<int32_t>(search_graph_prefetch_lines));
                    if (search_next_vector_prefetch_lines > 0) {
                        prefetch_lines_t1(
                            reinterpret_cast<const char*>(key_data_ + static_cast<size_t>(next_id) * dimension_),
                            static_cast<int32_t>(search_next_vector_prefetch_lines));
                    }
                }
            }
        }
    }

    visited_list_pool_->releaseVisitedList(vl);

    if (search_queue.size() < k) {
        std::stringstream ss;
        ss << "not enough results: " << search_queue.size() << ", expected: " << k;
        throw std::runtime_error(ss.str());
    }

    for (size_t i = 0; i < k; ++i) {
        indices[i] = search_queue[i].id;
        res_dists[i] = search_queue[i].distance;
    }

    return std::make_pair(cmps, hops);
}

void IndexSymGraph::Search(const float* query, const float* x, size_t k, const Parameters& parameters,
                          unsigned* indices, float* res_dists) {
    size_t qid = 0;
    std::vector<float> dists(k);
    SearchKey(query, k, qid, parameters, indices, dists);
    for (size_t i = 0; i < k; ++i) {
        res_dists[i] = dists[i];
    }
}

void IndexSymGraph::SaveIndex(const char* filename) {
    std::ofstream out(filename, std::ios::binary | std::ios::out);
    if (!out.is_open()) {
        throw std::runtime_error("cannot open file for saving");
    }

    // Write metadata
    out.write((char*)&key_ep_, sizeof(uint32_t));
    uint32_t n_keys = num_keys_.load();
    out.write((char*)&n_keys, sizeof(uint32_t));
    uint8_t normalize_flag = need_normalize ? 1 : 0;
    out.write((char*)&normalize_flag, sizeof(uint8_t));

    // Write modal + connectivity neighbors
    for (uint32_t i = 0; i < n_keys; ++i) {
        uint32_t modal_size = key_modal_graph_[i].size();
        uint32_t connect_size = key_connect_graph_[i].size();
        out.write((char*)&modal_size, sizeof(uint32_t));
        out.write((char*)key_modal_graph_[i].data(), sizeof(uint32_t) * modal_size);
        out.write((char*)&connect_size, sizeof(uint32_t));
        out.write((char*)key_connect_graph_[i].data(), sizeof(uint32_t) * connect_size);
    }

    // Write k2q_bridge
    for (uint32_t i = 0; i < n_keys; ++i) {
        uint32_t bridge_size = k2q_bridge_[i].size();
        out.write((char*)&bridge_size, sizeof(uint32_t));
        for (const auto& [dist, qid] : k2q_bridge_[i]) {
            out.write((char*)&dist, sizeof(float));
            out.write((char*)&qid, sizeof(uint32_t));
        }
    }

    // Write query graph metadata
    uint32_t n_queries = num_queries_.load();
    out.write((char*)&query_ep_, sizeof(uint32_t));
    out.write((char*)&n_queries, sizeof(uint32_t));

    // Write query modal + connectivity neighbors
    for (uint32_t i = 0; i < n_queries; ++i) {
        uint32_t modal_size = query_modal_graph_[i].size();
        uint32_t connect_size = query_connect_graph_[i].size();
        out.write((char*)&modal_size, sizeof(uint32_t));
        out.write((char*)query_modal_graph_[i].data(), sizeof(uint32_t) * modal_size);
        out.write((char*)&connect_size, sizeof(uint32_t));
        out.write((char*)query_connect_graph_[i].data(), sizeof(uint32_t) * connect_size);
    }

    // Write q2k_bridge flag + data (optional)
    uint8_t q2k_flag = (q2k_bridge_.size() >= n_queries && n_queries > 0) ? 1 : 0;
    out.write((char*)&q2k_flag, sizeof(uint8_t));
    if (q2k_flag) {
        for (uint32_t i = 0; i < n_queries; ++i) {
            uint32_t bridge_size = q2k_bridge_[i].size();
            out.write((char*)&bridge_size, sizeof(uint32_t));
            for (const auto& [dist, kid] : q2k_bridge_[i]) {
                out.write((char*)&dist, sizeof(float));
                out.write((char*)&kid, sizeof(uint32_t));
            }
        }
    }

    out.close();
    std::cout << "Index saved to " << filename << std::endl;
}

void IndexSymGraph::LoadIndex(const char* filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("cannot open file for loading");
    }

    // Read metadata
    in.read((char*)&key_ep_, sizeof(uint32_t));
    uint32_t n_keys;
    in.read((char*)&n_keys, sizeof(uint32_t));
    uint8_t normalize_flag;
    in.read((char*)&normalize_flag, sizeof(uint8_t));
    need_normalize = (normalize_flag != 0);

    // Resize structures
    key_modal_graph_.resize(n_keys);
    key_connect_graph_.resize(n_keys);
    key_locks_ = std::vector<std::mutex>(n_keys);

    float out_degree = 0.0;

    for (uint32_t i = 0; i < n_keys; ++i) {
        uint32_t modal_size;
        in.read((char*)&modal_size, sizeof(modal_size));
        out_degree += modal_size;
        key_modal_graph_[i].resize(modal_size);
        in.read((char*)key_modal_graph_[i].data(), modal_size * sizeof(uint32_t));

        uint32_t connect_size;
        in.read((char*)&connect_size, sizeof(connect_size));
        out_degree += connect_size;
        key_connect_graph_[i].resize(connect_size);
        in.read((char*)key_connect_graph_[i].data(), connect_size * sizeof(uint32_t));
    }

    // Read k2q_bridge (if available)
    k2q_bridge_.resize(n_keys);
    k2q_bridge_locks_ = std::vector<std::mutex>(n_keys);
    if (in.peek() != EOF) {
        for (uint32_t i = 0; i < n_keys; ++i) {
            uint32_t bridge_size;
            in.read((char*)&bridge_size, sizeof(uint32_t));
            k2q_bridge_[i].resize(bridge_size);
            for (uint32_t j = 0; j < bridge_size; ++j) {
                float dist;
                uint32_t qid;
                in.read((char*)&dist, sizeof(float));
                in.read((char*)&qid, sizeof(uint32_t));
                k2q_bridge_[i][j] = {dist, qid};
            }
        }
        std::cout << "k2q_bridge loaded" << std::endl;
    }

    // Read query graph (if available)
    if (in.peek() != EOF) {
        in.read((char*)&query_ep_, sizeof(uint32_t));
        uint32_t n_queries;
        in.read((char*)&n_queries, sizeof(uint32_t));

        query_modal_graph_.resize(n_queries);
        query_connect_graph_.resize(n_queries);
        query_locks_ = std::vector<std::mutex>(n_queries);

        for (uint32_t i = 0; i < n_queries; ++i) {
            uint32_t modal_size;
            in.read((char*)&modal_size, sizeof(uint32_t));
            query_modal_graph_[i].resize(modal_size);
            in.read((char*)query_modal_graph_[i].data(), modal_size * sizeof(uint32_t));

            uint32_t connect_size;
            in.read((char*)&connect_size, sizeof(uint32_t));
            query_connect_graph_[i].resize(connect_size);
            in.read((char*)query_connect_graph_[i].data(), connect_size * sizeof(uint32_t));
        }
        num_queries_.store(n_queries);
        std::cout << "query graph loaded: " << n_queries << " nodes" << std::endl;

        // Read q2k_bridge (optional)
        if (in.peek() != EOF) {
            uint8_t q2k_flag = 0;
            in.read((char*)&q2k_flag, sizeof(uint8_t));
            if (q2k_flag && in.peek() != EOF) {
                q2k_bridge_.resize(n_queries);
                q2k_bridge_locks_ = std::vector<std::mutex>(n_queries);
                for (uint32_t i = 0; i < n_queries; ++i) {
                    uint32_t bridge_size;
                    in.read((char*)&bridge_size, sizeof(uint32_t));
                    q2k_bridge_[i].resize(bridge_size);
                    for (uint32_t j = 0; j < bridge_size; ++j) {
                        float dist;
                        uint32_t kid;
                        in.read((char*)&dist, sizeof(float));
                        in.read((char*)&kid, sizeof(uint32_t));
                        q2k_bridge_[i][j] = {dist, kid};
                    }
                }
                std::cout << "q2k_bridge loaded" << std::endl;
            }
        }
    }

    num_keys_.store(n_keys);
    BuildSearchGraphFastPath();
    in.close();

    std::cout << "Index loaded from " << filename << ", ep: " << key_ep_
              << ", avg_degree: " << out_degree / n_keys
              << ", need_normalize: " << (need_normalize ? "true" : "false") << std::endl;
}

void IndexSymGraph::LoadKeyData(const char* key_file) {
    uint32_t n_pts, dim;
    load_meta<float>(key_file, n_pts, dim);

    float* data = nullptr;
    load_data<float>(key_file, n_pts, dim, data);

    key_data_ = data;
    nd_ = n_pts;
    // dimension_ is const, set in constructor

    if (need_normalize) {
        std::cout << "Normalizing key data" << std::endl;
        float* mutable_data = const_cast<float*>(key_data_);
        for (size_t i = 0; i < n_pts; ++i) {
            normalize(mutable_data + i * dimension_, dimension_);
        }
    }
}

void IndexSymGraph::ReserveKeyCapacity(uint32_t total_keys, const Parameters& parameters) {
    if (total_keys <= key_modal_graph_.size()) {
        return;
    }
    InvalidateSearchGraphFastPath();

    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");
    size_t old_size = key_modal_graph_.size();

    key_modal_graph_.resize(total_keys);
    key_connect_graph_.resize(total_keys);
    k2q_bridge_.resize(total_keys);

    // std::mutex is neither copyable nor movable. Refresh lock arrays from scratch
    // before streaming insertion starts; there is no concurrent access at this point.
    std::vector<std::mutex> new_key_locks(total_keys);
    key_locks_.swap(new_key_locks);
    std::vector<std::mutex> new_k2q_bridge_locks(total_keys);
    k2q_bridge_locks_.swap(new_k2q_bridge_locks);

    for (size_t i = old_size; i < total_keys; ++i) {
        key_modal_graph_[i].reserve(M_pjbp * SYMGRAPH_SLACK);
        key_connect_graph_[i].reserve(M_pjbp * SYMGRAPH_SLACK * 2);
        k2q_bridge_[i].reserve(M_bridge);
    }

    std::cout << "Reserved key capacity for streaming: old_keys=" << old_size
              << ", total_keys=" << total_keys << std::endl;
}

void IndexSymGraph::ReserveQueryCapacity(uint32_t total_queries, const Parameters& parameters) {
    if (total_queries <= query_modal_graph_.size()) {
        return;
    }
    InvalidateSearchGraphFastPath();

    uint32_t M_bridge = parameters.Get<uint32_t>("M_bridge");
    uint32_t M_pjbp = parameters.Get<uint32_t>("M_pjbp");
    size_t old_size = query_modal_graph_.size();

    query_modal_graph_.resize(total_queries);
    query_connect_graph_.resize(total_queries);
    q2k_bridge_.resize(total_queries);

    std::vector<std::mutex> new_query_locks(total_queries);
    query_locks_.swap(new_query_locks);
    std::vector<std::mutex> new_q2k_bridge_locks(total_queries);
    q2k_bridge_locks_.swap(new_q2k_bridge_locks);

    for (size_t i = old_size; i < total_queries; ++i) {
        query_modal_graph_[i].reserve(M_pjbp * SYMGRAPH_SLACK);
        query_connect_graph_[i].reserve(M_pjbp * SYMGRAPH_SLACK * 2);
        q2k_bridge_[i].reserve(M_bridge);
    }

    std::cout << "Reserved query capacity for streaming: old_queries=" << old_size
              << ", total_queries=" << total_queries << std::endl;
}

void IndexSymGraph::Save(const char* filename) { SaveIndex(filename); }

void IndexSymGraph::Load(const char* filename) { LoadIndex(filename); }

void IndexSymGraph::SaveProjectionGraph(const char* filename) {
    std::ofstream out(filename, std::ios::binary | std::ios::out);
    if (!out.is_open()) {
        throw std::runtime_error("cannot open file for saving projection graph");
    }

    out.write((char*)&key_ep_, sizeof(uint32_t));
    uint32_t n_keys = num_keys_.load();
    out.write((char*)&n_keys, sizeof(uint32_t));
    uint8_t normalize_flag = need_normalize ? 1 : 0;
    out.write((char*)&normalize_flag, sizeof(uint8_t));

    uint64_t total_edges = 0;
    for (uint32_t i = 0; i < n_keys; ++i) {
        // Merge modal + connect into one neighbor list
        uint32_t modal_size = key_modal_graph_[i].size();
        uint32_t connect_size = key_connect_graph_[i].size();
        uint32_t nbr_size = modal_size + connect_size;
        out.write((char*)&nbr_size, sizeof(uint32_t));
        out.write((char*)key_modal_graph_[i].data(), sizeof(uint32_t) * modal_size);
        out.write((char*)key_connect_graph_[i].data(), sizeof(uint32_t) * connect_size);
        total_edges += nbr_size;
    }

    out.close();
    std::cout << "Projection graph saved to " << filename
              << ", num_keys: " << n_keys
              << ", avg_degree: " << (double)total_edges / n_keys << std::endl;
}

void IndexSymGraph::LoadProjectionGraph(const char* filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("cannot open file for loading projection graph");
    }

    in.read((char*)&key_ep_, sizeof(uint32_t));
    uint32_t n_keys;
    in.read((char*)&n_keys, sizeof(uint32_t));
    uint8_t normalize_flag;
    in.read((char*)&normalize_flag, sizeof(uint8_t));
    need_normalize = (normalize_flag != 0);

    num_keys_.store(n_keys);
    key_modal_graph_.resize(n_keys);
    key_connect_graph_.resize(n_keys);
    key_locks_ = std::vector<std::mutex>(n_keys);

    uint64_t total_edges = 0;
    for (uint32_t i = 0; i < n_keys; ++i) {
        uint32_t nbr_size;
        in.read((char*)&nbr_size, sizeof(uint32_t));
        key_modal_graph_[i].resize(nbr_size);
        in.read((char*)key_modal_graph_[i].data(), sizeof(uint32_t) * nbr_size);
        // connect graph stays empty — all neighbors loaded into modal
        total_edges += nbr_size;
    }

    BuildSearchGraphFastPath();
    in.close();
    std::cout << "Projection graph loaded from " << filename
              << ", ep: " << key_ep_
              << ", num_keys: " << n_keys
              << ", avg_degree: " << (double)total_edges / n_keys
              << ", need_normalize: " << (need_normalize ? "true" : "false") << std::endl;
}

void IndexSymGraph::BruteForceKNN(const float* query, const float* data, uint32_t n_data, uint32_t k,
                                  std::vector<uint32_t>& result) {
    std::vector<std::pair<float, uint32_t>> dists;
    dists.reserve(n_data);
    for (uint32_t i = 0; i < n_data; ++i) {
        float d = distance_->compare(query, data + i * dimension_, dimension_);
        dists.push_back({d, i});
    }
    std::partial_sort(dists.begin(), dists.begin() + std::min((uint32_t)k, n_data), dists.end());
    for (uint32_t i = 0; i < std::min(k, n_data); ++i) {
        result.push_back(dists[i].second);
    }
}

void IndexSymGraph::SearchQueryGraph(const float* query, uint32_t k, const Parameters& parameters,
                                     std::vector<std::pair<float, uint32_t>>& results) {
    uint32_t L_pq = parameters.Get<uint32_t>("L_pjpq");
    boost::dynamic_bitset<> visited(num_queries_.load(), false);
    std::vector<Neighbor> full_retset;
    full_retset.reserve(L_pq);
    NeighborPriorityQueue search_pool;

    SearchQueryGraphInternal(search_pool, query, UINT32_MAX, parameters, visited, full_retset);

    results.clear();
    for (size_t i = 0; i < std::min((size_t)k, search_pool.size()); ++i) {
        results.push_back({search_pool[i].distance, search_pool[i].id});
    }
}

void IndexSymGraph::SearchKeyGraph(const float* query, uint32_t k, const Parameters& parameters,
                                   std::vector<std::pair<float, uint32_t>>& results) {
    uint32_t L_pq = parameters.Get<uint32_t>("L_pjpq");
    boost::dynamic_bitset<> visited(num_keys_.load(), false);
    std::vector<Neighbor> full_retset;
    full_retset.reserve(L_pq);
    NeighborPriorityQueue search_pool;

    SearchKeyGraphInternal(search_pool, query, UINT32_MAX, parameters, visited, full_retset);

    results.clear();
    for (size_t i = 0; i < std::min((size_t)k, search_pool.size()); ++i) {
        results.push_back({search_pool[i].distance, search_pool[i].id});
    }
}

}  // namespace efanna2e
