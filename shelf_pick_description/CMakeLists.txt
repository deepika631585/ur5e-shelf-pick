cmake_minimum_required(VERSION 3.8)
project(shelf_pick_description)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Python module (geometry helpers + world generator) shared by other packages.
ament_python_install_package(${PROJECT_NAME})

install(DIRECTORY config worlds urdf srdf
  DESTINATION share/${PROJECT_NAME})

ament_package()
