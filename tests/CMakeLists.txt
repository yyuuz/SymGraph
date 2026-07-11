set(CMAKE_CXX_STANDARD 17)

target_link_libraries(${PROJECT_NAME}
	gtest
	gtest_main
	# mockcpp
	pthread
	)

	# Locate GTest
find_package(GTest REQUIRED)
include_directories(${GTEST_INCLUDE_DIRS})

# SYMGRAPH tests
add_executable(test_build_symgraph test_build_symgraph.cpp)
target_link_libraries(test_build_symgraph ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)

add_executable(test_search_symgraph test_search_symgraph.cpp)
target_link_libraries(test_search_symgraph ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)

add_executable(test_streaming_insert_symgraph test_streaming_insert_symgraph.cpp)
target_link_libraries(test_streaming_insert_symgraph ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)

add_executable(test_streaming_dual_insert_symgraph test_streaming_dual_insert_symgraph.cpp)
target_link_libraries(test_streaming_dual_insert_symgraph ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)

add_executable(test_insert_queries_into_existing_index test_insert_queries_into_existing_index.cpp)
target_link_libraries(test_insert_queries_into_existing_index ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)
