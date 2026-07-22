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

add_executable(update_test update_test.cpp)
target_link_libraries(update_test ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)

add_executable(search_test search_test.cpp)
target_link_libraries(search_test ${GTEST_LIBRARIES} pthread ${PROJECT_NAME} Boost::program_options)
