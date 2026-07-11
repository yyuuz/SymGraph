#include "index_symgraph_common.h"

namespace efanna2e {
uint32_t IndexSymGraph::AddKey(const float* key_vec, const Parameters& parameters) {
    InvalidateSearchGraphFastPath();
    uint32_t k_new = num_keys_.fetch_add(1);
    if (k_new >= key_modal_graph_.size()) {
        return k_new;
    }
    AddKeyWithId(key_vec, k_new, parameters);
    return k_new;
}
}  // namespace efanna2e
