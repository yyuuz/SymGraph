#pragma once

#include "index_symgraph.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <queue>
#include <random>
#include <sstream>
#include <unordered_set>
#include <utility>

#include "efanna2e/exceptions.h"

#define SYMGRAPH_SLACK 2

namespace efanna2e {

template <typename T>
inline T GetOptionalParameter(const Parameters& parameters, const std::string& name, T default_value) {
    try {
        return parameters.Get<T>(name);
    } catch (...) {
        return default_value;
    }
}

}  // namespace efanna2e
