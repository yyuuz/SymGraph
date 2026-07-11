//
// Copyright (c) 2024. SYMGRAPH: Symmetric Dynamic Graph for Cross-Modal ANN Search
//

#ifndef INDEX_SYMGRAPH_H
#define INDEX_SYMGRAPH_H

#include <atomic>
#include <boost/dynamic_bitset.hpp>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <vector>

#include "efanna2e/index.h"
#include "efanna2e/neighbor.h"
#include "efanna2e/parameters.h"
#include "efanna2e/util.h"
#include "visited_list_pool.h"

namespace efanna2e {

// SYMGRAPH: Symmetric Dynamic Graph for Cross-Modal Approximate Nearest Neighbor Search
// Core properties:
// 1. Dynamic bidirectional bridges (q2k_bridge_, k2q_bridge_)
// 2. Dual graph architecture on key/query modalities
// 3. Streaming insertion and update-oriented maintenance

class IndexSymGraph : public Index {
    typedef std::vector<std::vector<uint32_t>> CompactGraph;

   public:
    explicit IndexSymGraph(const size_t dimension, const size_t max_elements, Metric m);
    virtual ~IndexSymGraph();

    // Base interface
    virtual void Save(const char* filename) override;
    virtual void Load(const char* filename) override;
    virtual void Search(const float* query, const float* x, size_t k, const Parameters& parameters,
                        unsigned* indices, float* res_dists) override;
    virtual void Build(size_t n, const float* data, const Parameters& parameters) override;

    // Build and search interface
    void BuildSymGraph(size_t n_query, const float* query_data, size_t n_key, const float* key_data,
                      const Parameters& parameters);

    std::pair<uint32_t, uint32_t> SearchKey(const float* query, size_t k, size_t& qid,
                                            const Parameters& parameters, unsigned* indices,
                                            std::vector<float>& res_dists);

    // Online update interface
    uint32_t AddKey(const float* key_vec, const Parameters& parameters);
    uint32_t AddQuery(const float* query_vec, const Parameters& parameters);
    void AddKeyWithId(const float* key_vec, uint32_t k_id, const Parameters& parameters);
    void AddQueryWithId(const float* query_vec, uint32_t q_id, const Parameters& parameters);
    void AddQueryWithLocalKeyRepairWithId(const float* query_vec, uint32_t q_id, const Parameters& parameters);
    void BatchAddQueriesWithIds(uint32_t query_begin_id, uint32_t query_end_id, const Parameters& parameters);

    // Persistence interface
    void SaveIndex(const char* filename);
    void LoadIndex(const char* filename);

    // Projection-graph persistence
    void SaveProjectionGraph(const char* filename);
    void LoadProjectionGraph(const char* filename);

    // External data attachment
    void LoadKeyData(const char* key_file);

    // Runtime setup
    void InitVisitedListPool(uint32_t num_threads) {
        if (visited_list_pool_ != nullptr) {
            delete visited_list_pool_;
        }
        uint32_t pool_size = key_modal_graph_.empty() ? num_keys_.load()
                                                      : static_cast<uint32_t>(key_modal_graph_.size());
        visited_list_pool_ = new VisitedListPool(num_threads, pool_size);
    }

    // Accessors
    CompactGraph& GetKeyGraph() { return key_modal_graph_; }
    CompactGraph& GetQueryGraph() { return query_modal_graph_; }
    CompactGraph& GetKeyConnectGraph() { return key_connect_graph_; }
    CompactGraph& GetQueryConnectGraph() { return query_connect_graph_; }
    uint32_t GetNumKeys() const { return num_keys_.load(); }
    uint32_t GetNumQueries() const { return num_queries_.load(); }
    std::vector<std::vector<std::pair<float, uint32_t>>>& GetK2QBridge() { return k2q_bridge_; }
    std::vector<std::vector<std::pair<float, uint32_t>>>& GetQ2KBridge() { return q2k_bridge_; }

    // Diagnostic and refresh helpers
    void SearchQueryGraph(const float* query, uint32_t k, const Parameters& parameters,
                          std::vector<std::pair<float, uint32_t>>& results);

    void SearchKeyGraph(const float* query, uint32_t k, const Parameters& parameters,
                        std::vector<std::pair<float, uint32_t>>& results);

    // Capacity management
    void ReserveKeyCapacity(uint32_t total_keys, const Parameters& parameters);

    void ReserveQueryCapacity(uint32_t total_queries, const Parameters& parameters);

    // Refresh interface
    void RefreshIndex(const Parameters& parameters);
    void RefreshAllBridges(const Parameters& parameters);
    void RefreshKeyGraph(const Parameters& parameters);
    void RefreshQueryGraph(const Parameters& parameters);

    // External data pointers
    void SetQueryData(const float* query_data, uint32_t num_queries) {
        query_data_ = query_data;
        num_queries_.store(num_queries);
    }

    void SetKeyData(const float* key_data, uint32_t num_keys) {
        key_data_ = key_data;
        num_keys_.store(num_keys);
    }

    bool need_normalize = false;
    VisitedListPool* visited_list_pool_{nullptr};

   private:
    // Dual graph structure (modal neighbors from phase 1)
    CompactGraph key_modal_graph_;
    CompactGraph query_modal_graph_;

    // Connectivity enhancement graph (phase 2)
    CompactGraph key_connect_graph_;
    CompactGraph query_connect_graph_;

    // Dynamic bridges stored as sorted (distance, id) pairs.
    std::vector<std::vector<std::pair<float, uint32_t>>> q2k_bridge_;  // Query -> (dist, key_id) sorted
    std::vector<std::vector<std::pair<float, uint32_t>>> k2q_bridge_;  // Key -> (dist, query_id) sorted

    // Vector data pointers
    const float* key_data_{nullptr};
    const float* query_data_{nullptr};

    // Entry points
    uint32_t key_ep_{0};
    uint32_t query_ep_{0};

    // Counters
    std::atomic<uint32_t> num_keys_{0};
    std::atomic<uint32_t> num_queries_{0};
    uint32_t max_elements_;

    // Dimension helpers
    uint32_t u32_dimension_;

    // Locks for thread safety
    std::vector<std::mutex> key_locks_;
    std::vector<std::mutex> query_locks_;
    std::vector<std::mutex> q2k_bridge_locks_;
    std::vector<std::mutex> k2q_bridge_locks_;

    // Time statistics for streaming insertion
    std::atomic<double> time_cross_modal_search_{0.0};
    std::atomic<double> time_bridge_maintenance_{0.0};
    std::atomic<double> time_phase1_build_{0.0};
    std::atomic<double> time_same_modal_search_{0.0};
    std::atomic<double> time_phase2_build_{0.0};

    // Read-only key-graph snapshot for search-only fast path.
    std::vector<uint32_t> search_graph_offsets_;
    std::vector<uint32_t> search_graph_neighbors_;
    bool search_graph_fast_path_enabled_{false};

    // Build and search internals
    void ColdStartBuild(size_t cold_start_size, const Parameters& parameters);

    void CalculateKeyEp();
    void CalculateQueryEp();

    void BuildSearchGraphFastPath();
    void InvalidateSearchGraphFastPath();

    void SearchKeyGraphInternal(NeighborPriorityQueue& search_queue, const float* query, uint32_t tgt,
                                const Parameters& parameters, boost::dynamic_bitset<>& visited,
                                std::vector<Neighbor>& full_retset);

    void SearchQueryGraphInternal(NeighborPriorityQueue& search_queue, const float* query, uint32_t tgt,
                                  const Parameters& parameters, boost::dynamic_bitset<>& visited,
                                  std::vector<Neighbor>& full_retset);

    // Graph maintenance helpers
    void PruneCandidates(std::vector<Neighbor>& candidates, const float* query, uint32_t tgt,
                         const float* data, const Parameters& parameters, std::vector<uint32_t>& pruned_list);

    void PruneCandidatesCrossModal(std::vector<uint32_t>& candidates, uint32_t tgt,
                                   const float* data, const float* cross_modal_data,
                                   const std::vector<std::vector<std::pair<float, uint32_t>>>& bridges,
                                   const Parameters& parameters, std::vector<uint32_t>& pruned_list);

    void PruneSearchCandidates(std::vector<Neighbor>& search_pool, const float* query, uint32_t qid,
                               const float* data, CompactGraph& modal_graph,
                               CompactGraph& connect_graph, std::vector<std::mutex>& locks,
                               const Parameters& parameters, std::vector<uint32_t>& pruned_list);

    void KeyGraphAddReverse(uint32_t src_node, const Parameters& parameters);
    void QueryGraphAddReverse(uint32_t src_node, const Parameters& parameters);
    void KeySupplyAddReverse(uint32_t src_node, const Parameters& parameters);
    void QuerySupplyAddReverse(uint32_t src_node, const Parameters& parameters);

    void PruneConnectReverseCandidates(uint32_t tgt_node, const float* data,
                                       const Parameters& parameters, std::vector<uint32_t>& candidates);

    void UpdateQ2KBridge(uint32_t query_id, uint32_t new_key_id, const float* new_key_vec,
                         uint32_t M_bridge);
    void UpdateK2QBridge(uint32_t key_id, uint32_t new_query_id, const float* new_query_vec,
                         uint32_t M_bridge);

    void PropagateBridgeK2Q(uint32_t src_node, uint32_t des_node, uint32_t M_bridge);
    void PropagateBridgeQ2K(uint32_t src_node, uint32_t des_node, uint32_t M_bridge);

    void BruteForceKNN(const float* query, const float* data, uint32_t n_data, uint32_t k,
                       std::vector<uint32_t>& result);

    void RemoveKeyModalReverseLinks(uint32_t key_id);
    void RepairKeyModalNeighborhoodFromQuery(uint32_t query_id, const Parameters& parameters);
};

}  // namespace efanna2e

#endif  // INDEX_SYMGRAPH_H
