idf_component_register(
    SRCS "main.c"
    INCLUDE_DIRS "."
    REQUIRES esp_wifi esp_event esp_netif nvs_flash esp_driver_i2s esp_driver_i2c lwip
    PRIV_REQUIRES driver esp_timer esp_driver_uart
)
