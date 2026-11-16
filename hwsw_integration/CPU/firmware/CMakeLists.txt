cmake_minimum_required(VERSION 3.16)
# Build this application and its declared dependencies only. SSD1306 is driven
# directly over I2C; unrelated RGB LCD components must not enter the build.
set(COMPONENTS main)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(vovi_dual_oled)
