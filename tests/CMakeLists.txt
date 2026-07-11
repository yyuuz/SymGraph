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

# SYNAPSE tests
add_executable(test_build_synapse test_build_synapse.cpp)
target_link_libraries(test_build_synapse ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)

add_executable(test_search_synapse test_search_synapse.cpp)
target_link_libraries(test_search_synapse ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)

add_executable(test_streaming_insert_synapse test_streaming_insert_synapse.cpp)
target_link_libraries(test_streaming_insert_synapse ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)

add_executable(test_streaming_dual_insert_synapse test_streaming_dual_insert_synapse.cpp)
target_link_libraries(test_streaming_dual_insert_synapse ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)

add_executable(test_insert_queries_into_existing_index test_insert_queries_into_existing_index.cpp)
target_link_libraries(test_insert_queries_into_existing_index ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)
