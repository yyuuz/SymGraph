set(CMAKE_CXX_STANDARD 17)

set(CPP_SOURCES
    index.cpp
    index_symgraph_core.cpp
    index_symgraph_build.cpp
    index_symgraph_online_update.cpp
    index_symgraph_insert.cpp
    index_symgraph_graph.cpp
    index_symgraph_io_search.cpp
    index_symgraph_edge_compaction.cpp
)

add_library(${PROJECT_NAME} ${CPP_SOURCES})
add_library(${PROJECT_NAME}_s STATIC ${CPP_SOURCES})

#install()
