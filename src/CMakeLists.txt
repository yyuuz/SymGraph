set(CMAKE_CXX_STANDARD 17)

set(CPP_SOURCES
    index.cpp
    index_synapse_core.cpp
    index_synapse_build.cpp
    index_synapse_online_update.cpp
    index_synapse_insert.cpp
    index_synapse_graph.cpp
    index_synapse_io_search.cpp
    index_synapse_refresh.cpp
)

add_library(${PROJECT_NAME} ${CPP_SOURCES})
add_library(${PROJECT_NAME}_s STATIC ${CPP_SOURCES})

#install()
