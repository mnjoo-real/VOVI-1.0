cmake_minimum_required(VERSION 3.16)
# SSD1306 uses our I2C implementation, not ESP-IDF's RGB LCD component.
set(COMPONENTS main)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(vovi_dual_oled)
