#include "index_symgraph_common.h"

namespace efanna2e {

IndexSymGraph::IndexSymGraph(const size_t dimension, const size_t max_elements, Metric m)
    : Index(dimension, max_elements, m), max_elements_(max_elements) {
    u32_dimension_ = static_cast<uint32_t>(dimension);
    // Only COSINE needs normalization.
    // INNER_PRODUCT should preserve vector magnitude information.
    if (m == efanna2e::COSINE) {
        need_normalize = true;
    }
}

IndexSymGraph::~IndexSymGraph() {
    if (visited_list_pool_ != nullptr) {
        delete visited_list_pool_;
    }
}

void IndexSymGraph::Build(size_t n, const float* data, const Parameters& parameters) {
    // Not used for SYMGRAPH - use BuildSymGraph instead
}

}  // namespace efanna2e
