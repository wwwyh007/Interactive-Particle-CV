cmake_minimum_required(VERSION 3.15)

project(InteractiveParticleCV LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 解决 MSVC 编译器中文乱码和 C2001 报错的工程级规范
if(MSVC)
    add_compile_options(/utf-8)
endif()

# 查找核心依赖包
find_package(OpenCV REQUIRED)
find_package(OpenGL REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)

# 加载源文件
file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS "src/*.cpp")

# 生成可执行文件
add_executable(${PROJECT_NAME} ${SOURCES})
target_compile_definitions(${PROJECT_NAME} PRIVATE
    PROJECT_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
)

# 链接库
target_link_libraries(${PROJECT_NAME} PRIVATE
    ${OpenCV_LIBS}
    OpenGL::GL
    glfw
    glad::glad
)
