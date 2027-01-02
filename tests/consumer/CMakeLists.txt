cmake_minimum_required(VERSION 3.25)
project(runq_consumer LANGUAGES C CXX)

# Links an installed runq package from both C and C++, without access to the source tree.
find_package(runq CONFIG REQUIRED)
enable_testing()
foreach(language IN ITEMS c cpp)
    add_executable(consumer_${language} consumer.${language})
    target_link_libraries(consumer_${language} PRIVATE runq::runq)
    add_test(NAME consumer_${language} COMMAND consumer_${language})
endforeach()
