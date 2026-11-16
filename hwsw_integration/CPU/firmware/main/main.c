/* VoVi ESP32-S3, ESP-IDF v5.4.x.
 * Hardware: 4 x INMP441 / 2 independent I2S stereo buses,
 *           2 x SSD1306 128x64 / 2 independent I2C buses.
 * Transport: authenticated binary TCP on trusted local Wi-Fi only.
 * No inference executes on the ESP32.
 * IMPORTANT: GPIO19/20 for OLED2 conflict with ESP32-S3 native USB.
 */
#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>

#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "driver/i2s_std.h"
#include "driver/i2c.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "esp_err.h"

#define TAG "VoVi"
#define MIC_RATE 16000
#define SAMPLES_PER_PACKET 256
#define AUDIO_QUEUE_DEPTH 64
#ifdef CONFIG_VOVI_RECONNECT_ON_DROP
#define RECONNECT_ON_DROP 1
#else
#define RECONNECT_ON_DROP 0
#endif
#define OLED_WIDTH 128
#define OLED_PAGES 8
#define OLED_BYTES (OLED_WIDTH * OLED_PAGES)
#define WIFI_READY BIT0

/* All protocol headers use little-endian fields, and S3 is little-endian.
 * See pc/protocol.py for the host mirror. */
typedef struct __attribute__((packed)) {
    char magic[4];
    uint8_t kind;         /* 0 = audio */
    uint8_t group;        /* 0 = MIC1/2 wearer RIGHT; 1 = MIC3/4 wearer LEFT */
    uint16_t samples;     /* stereo sample frames */
    uint32_t sequence;
    uint64_t first;       /* first sample index (per I2S bus) */
} audio_header_t;
typedef struct __attribute__((packed)) {
    audio_header_t h;
    int16_t pcm[SAMPLES_PER_PACKET * 2]; /* L,R interleaved */
} audio_packet_t;
typedef struct __attribute__((packed)) {
    char magic[4];
    uint8_t kind;        /* 1 = OLED frame */
    uint8_t screen;      /* 0/1 */
    uint32_t revision;
    uint16_t length;
} display_header_t;
_Static_assert(sizeof(audio_header_t) == 20, "incorrect audio protocol layout");
_Static_assert(sizeof(display_header_t) == 12, "incorrect display protocol layout");
_Static_assert(sizeof(audio_packet_t) == 1044, "incorrect PCM packet layout");

static EventGroupHandle_t g_wifi_flags;
static QueueHandle_t g_audio_queue;
static volatile bool g_socket_connected;
static volatile uint32_t g_dropped_packet_count;
static i2s_chan_handle_t g_i2s[2];
static uint8_t g_last_frame[2][OLED_BYTES];

/* ========================================================================
 * Wi-Fi
 * ======================================================================== */
static void wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    (void)data;
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(g_wifi_flags, WIFI_READY);
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        xEventGroupSetBits(g_wifi_flags, WIFI_READY);
        ESP_LOGI(TAG, "Wi-Fi connected; PC address %s:%d",
                 CONFIG_VOVI_SERVER_IP, CONFIG_VOVI_SERVER_PORT);
    }
}

static void init_wifi(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();
    g_wifi_flags = xEventGroupCreate();
    wifi_init_config_t config = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&config));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event, NULL));
    wifi_config_t station = {0};
    snprintf((char *)station.sta.ssid, sizeof(station.sta.ssid), "%s", CONFIG_VOVI_WIFI_SSID);
    snprintf((char *)station.sta.password, sizeof(station.sta.password), "%s", CONFIG_VOVI_WIFI_PASSWORD);
    station.sta.threshold.authmode = WIFI_AUTH_OPEN;
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &station));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_start());
}

/* ========================================================================
 * SSD1306 I2C: bus0 GPIO17/18, bus1 GPIO19/20.
 * The hardware must actually be SSD1306, 128x64, address from menuconfig.
 * ======================================================================== */
static esp_err_t oled_write(uint8_t screen, uint8_t marker, const uint8_t *data, size_t len)
{
    if (screen > 1 || len > OLED_WIDTH) return ESP_ERR_INVALID_ARG;
    uint8_t bytes[1 + OLED_WIDTH];
    bytes[0] = marker; /* 0x00 command, 0x40 data */
    memcpy(bytes + 1, data, len);
    return i2c_master_write_to_device((i2c_port_t)screen, CONFIG_VOVI_OLED_ADDR,
                                       bytes, len + 1, pdMS_TO_TICKS(250));
}
static esp_err_t oled_command(uint8_t screen, uint8_t cmd)
{
    return oled_write(screen, 0x00, &cmd, 1);
}
static esp_err_t oled_show(uint8_t screen, const uint8_t *buffer)
{
    for (uint8_t page = 0; page < OLED_PAGES; ++page) {
        esp_err_t e = oled_command(screen, 0xB0 | page);
        if (e != ESP_OK) return e;
        e = oled_command(screen, 0x00);
        if (e != ESP_OK) return e;
        e = oled_command(screen, 0x10);
        if (e != ESP_OK) return e;
        e = oled_write(screen, 0x40, buffer + page * OLED_WIDTH, OLED_WIDTH);
        if (e != ESP_OK) return e;
    }
    return ESP_OK;
}
static void oled_init_single(uint8_t screen, int sda, int scl)
{
    i2c_config_t cfg = {
        .mode = I2C_MODE_MASTER,
        .sda_io_num = sda,
        .scl_io_num = scl,
        .sda_pullup_en = GPIO_PULLUP_ENABLE,
        .scl_pullup_en = GPIO_PULLUP_ENABLE,
        .master.clk_speed = 400000,
        .clk_flags = 0,
    };
    ESP_ERROR_CHECK(i2c_param_config((i2c_port_t)screen, &cfg));
    ESP_ERROR_CHECK(i2c_driver_install((i2c_port_t)screen, I2C_MODE_MASTER, 0, 0, 0));
    static const uint8_t init_commands[] = {
        0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14,
        0x20, 0x02, /* page addressing mode */
        0xA1, 0xC8, 0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1,
        0xDB, 0x40, 0xA4, 0xA6, 0x2E, 0xAF,
    };
    for (size_t i = 0; i < sizeof(init_commands); ++i) {
        esp_err_t e = oled_command(screen, init_commands[i]);
        if (e != ESP_OK) {
            ESP_LOGE(TAG, "OLED%d not responding (I2C SDA=%d SCL=%d address=0x%02x): %s",
                     screen + 1, sda, scl, CONFIG_VOVI_OLED_ADDR, esp_err_to_name(e));
            return; /* Do not abort audio when OLED disconnected. */
        }
    }
    /* Distinct, visibly different patterns to validate both OLEDs. */
    for (int p = 0; p < OLED_PAGES; ++p)
        for (int x = 0; x < OLED_WIDTH; ++x)
            g_last_frame[screen][p * OLED_WIDTH + x] =
                (screen == 0 ? ((x / 16) % 2 ? 0x18 : 0x00) : ((p + x / 16) % 2 ? 0xAA : 0x00));
    ESP_ERROR_CHECK_WITHOUT_ABORT(oled_show(screen, g_last_frame[screen]));
    ESP_LOGI(TAG, "OLED%d initialized, SDA=%d SCL=%d", screen + 1, sda, scl);
}

/* ========================================================================
 * Two separate I2S controllers (each receives TWO stereo mic slots).
 * INMP441 commonly supplies 24-bit sample bits left-aligned in signed32.
 * Verify slot polarity/sign alignment against a known recording before
 * claiming calibrated audio. PCM_SHIFT is configurable in menuconfig.
 * ======================================================================== */
static void init_i2s(uint8_t group, i2s_port_t port, int bclk, int ws, int din)
{
    i2s_chan_config_t channel = I2S_CHANNEL_DEFAULT_CONFIG(port, I2S_ROLE_MASTER);
    channel.dma_desc_num = 8;
    channel.dma_frame_num = SAMPLES_PER_PACKET;
    ESP_ERROR_CHECK(i2s_new_channel(&channel, NULL, &g_i2s[group]));
    i2s_std_config_t cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(MIC_RATE),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
            I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = (gpio_num_t)bclk,
            .ws = (gpio_num_t)ws,
            .dout = I2S_GPIO_UNUSED,
            .din = (gpio_num_t)din,
            .invert_flags = {0},
        },
    };
    cfg.slot_cfg.slot_mask = I2S_STD_SLOT_BOTH;
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(g_i2s[group], &cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(g_i2s[group]));
    ESP_LOGI(TAG, "I2S%d: BCLK=%d WS=%d DIN=%d (16kHz, stereo 32-bit)",
             (int)port, bclk, ws, din);
}
static int16_t raw_to_pcm16(int32_t sample)
{
    int32_t scaled = sample >> CONFIG_VOVI_MIC_PCM_SHIFT;
    scaled *= CONFIG_VOVI_MIC_PCM_GAIN;
    if (scaled > INT16_MAX) return INT16_MAX;
    if (scaled < INT16_MIN) return INT16_MIN;
    return (int16_t)scaled;
}

static void microphone_task(void *param)
{
    uint8_t group = (uint8_t)(uintptr_t)param;
    int32_t raw[SAMPLES_PER_PACKET * 2];
    uint64_t first_index = 0;
    uint32_t sequence = 0;
    while (true) {
        size_t read_bytes = 0;
        esp_err_t e = i2s_channel_read(g_i2s[group], raw, sizeof(raw),
                                       &read_bytes, 500);
        if (e != ESP_OK || read_bytes == 0) {
            ESP_LOGW(TAG, "I2S group%d DMA timeout/error %s", group, esp_err_to_name(e));
            ++g_dropped_packet_count;
            continue;
        }
        /* Do not silently reframe a malformed partial DMA sample. */
        if (read_bytes % (sizeof(int32_t) * 2) != 0) {
            ESP_LOGW(TAG, "I2S group%d received partial stereo frame", group);
            ++g_dropped_packet_count;
            continue;
        }
        uint16_t samples = (uint16_t)(read_bytes / (sizeof(int32_t) * 2));
        audio_packet_t packet = {0};
        memcpy(packet.h.magic, "VOV1", 4);
        packet.h.kind = 0;
        packet.h.group = group;
        packet.h.samples = samples;
        packet.h.sequence = sequence++;
        packet.h.first = first_index;
        first_index += samples;
        for (size_t i = 0; i < (size_t)samples * 2; ++i)
            packet.pcm[i] = raw_to_pcm16(raw[i]);
        if (g_socket_connected &&
            xQueueSend(g_audio_queue, &packet, 0) != pdTRUE) {
            /* Overflow means broken audio continuity. Force reconnect. */
            ++g_dropped_packet_count;
        }
    }
}

/* ========================================================================
 * TCP socket send/receive. Blocking in these tasks NEVER blocks I2S DMA.
 * ======================================================================== */
static bool send_all(int fd, const void *ptr, size_t size)
{
    const uint8_t *p = ptr;
    while (size) {
        int n = send(fd, p, size, 0);
        if (n <= 0) return false;
        p += n; size -= (size_t)n;
    }
    return true;
}
static bool recv_all(int fd, void *ptr, size_t size)
{
    uint8_t *p = ptr;
    while (size) {
        int n = recv(fd, p, size, 0);
        if (n <= 0) return false;
        p += n; size -= (size_t)n;
    }
    return true;
}
typedef struct {
    int socket;
    volatile bool alive;
    TaskHandle_t owner;
} display_state_t;
static void display_receive_task(void *param)
{
    display_state_t *state = (display_state_t *)param;
    uint32_t last_rev[2] = {0, 0};
    uint8_t frame[OLED_BYTES];
    while (state->alive) {
        display_header_t h;
        if (!recv_all(state->socket, &h, sizeof(h))) {
            ESP_LOGW(TAG, "Display receiver: recv header failed (errno=%d)", errno);
            break;
        }
        if (memcmp(h.magic, "VOV1", 4) || h.kind != 1 || h.screen > 1 || h.length != OLED_BYTES) {
            ESP_LOGE(TAG, "Invalid display packet header");
            break;
        }
        if (!recv_all(state->socket, frame, OLED_BYTES)) break;
        if (h.revision <= last_rev[h.screen]) continue;
        last_rev[h.screen] = h.revision;
        memcpy(g_last_frame[h.screen], frame, OLED_BYTES);
        if (oled_show(h.screen, g_last_frame[h.screen]) != ESP_OK)
            ESP_LOGW(TAG, "OLED%d update failed", h.screen + 1);
    }
    state->alive = false;
    g_socket_connected = false;
    /* Socket owned/closed by sender; notify sender before it frees stack state. */
    xTaskNotifyGive(state->owner);
    vTaskDelete(NULL);
}

static int connect_pc(void)
{
    int fd = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    if (fd < 0) return -1;
    struct sockaddr_in target = {0};
    target.sin_family = AF_INET;
    target.sin_port = htons(CONFIG_VOVI_SERVER_PORT);
    if (inet_pton(AF_INET, CONFIG_VOVI_SERVER_IP, &target.sin_addr) != 1 ||
        connect(fd, (struct sockaddr *)&target, sizeof(target)) != 0) {
        close(fd); return -1;
    }
    const int nodelay = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    const struct timeval send_timeout = {.tv_sec = 3, .tv_usec = 0};
    /* Protect audio continuity if the PC or Wi-Fi stops consuming packets. */
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &send_timeout, sizeof(send_timeout));
    /* Exactly 36 bytes: 4-byte magic and zero-padded 32-byte auth token. */
    uint8_t auth[36] = {0};
    memcpy(auth, "VOV1", 4);
    size_t tok_len = strlen(CONFIG_VOVI_AUTH_TOKEN);
    if (tok_len == 0 || tok_len > 32) { close(fd); return -1; }
    memcpy(auth + 4, CONFIG_VOVI_AUTH_TOKEN, tok_len);
    char reply[4];
    if (!send_all(fd, auth, sizeof(auth)) || !recv_all(fd, reply, sizeof(reply)) ||
        memcmp(reply, "OKAY", 4)) {
        ESP_LOGE(TAG, "PC rejected authentication/transport");
        close(fd); return -1;
    }
    return fd;
}

static void tcp_sender_task(void *param)
{
    (void)param;
    audio_packet_t packet;
    while (true) {
        xEventGroupWaitBits(g_wifi_flags, WIFI_READY, pdFALSE, pdTRUE, portMAX_DELAY);
        int fd = connect_pc();
        if (fd < 0) {
            ESP_LOGW(TAG, "PC connection failed; retry after 2 seconds");
            vTaskDelay(pdMS_TO_TICKS(2000));
            continue;
        }
        /* Old packets were recorded before this session and cannot be appended. */
        xQueueReset(g_audio_queue);
        const uint32_t start_dropped = g_dropped_packet_count;
        display_state_t display_state = {.socket = fd, .alive = true,
                                         .owner = xTaskGetCurrentTaskHandle()};
        if (xTaskCreate(display_receive_task, "oled_rx", 5120, &display_state, 5, NULL) != pdPASS) {
            close(fd); vTaskDelay(pdMS_TO_TICKS(1000)); continue;
        }
        g_socket_connected = true;
        ESP_LOGI(TAG, "Authenticated to PC; transmitting stereo microphone pairs");
        while (display_state.alive &&
               (xEventGroupGetBits(g_wifi_flags) & WIFI_READY) &&
               (!RECONNECT_ON_DROP || g_dropped_packet_count == start_dropped)) {
            if (xQueueReceive(g_audio_queue, &packet, pdMS_TO_TICKS(200)) != pdTRUE)
                continue;
            size_t nbytes = sizeof(audio_header_t) + (size_t)packet.h.samples * 2 * sizeof(int16_t);
            if (!send_all(fd, &packet, nbytes)) {
                ESP_LOGW(TAG, "Session end cause: send failed (errno=%d)", errno);
                break;
            }
        }
        ESP_LOGW(TAG, "Session end state: display_alive=%d wifi_ready=%d dropped_delta=%u",
                 (int)display_state.alive,
                 (int)((xEventGroupGetBits(g_wifi_flags) & WIFI_READY) != 0),
                 (unsigned)(g_dropped_packet_count - start_dropped));
        g_socket_connected = false;
        display_state.alive = false;
        shutdown(fd, SHUT_RDWR); /* Unblocks OLED task's recv(). */
        /* Receiver uses stack-owned state. It must terminate before reconnect. */
        if (ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(3000)) == 0) {
            ESP_LOGE(TAG, "OLED receiver did not exit; stopping to avoid use-after-free");
            abort();
        }
        close(fd);
        ESP_LOGW(TAG, "Session ended; re-opening with clean audio boundary");
        vTaskDelay(pdMS_TO_TICKS(500));
    }
}

void app_main(void)
{
    ESP_LOGI(TAG, "VoVi 4MIC/2OLED firmware; ESP-IDF 5.4.x; TCP wire v1");
    if (!strlen(CONFIG_VOVI_WIFI_SSID) ||
        !strcmp(CONFIG_VOVI_AUTH_TOKEN, "CHANGE_ME_BEFORE_USE")) {
        ESP_LOGE(TAG, "Set Wi-Fi and token in `idf.py menuconfig` -> VoVi device settings");
        return;
    }
    esp_err_t result = nvs_flash_init();
    if (result == ESP_ERR_NVS_NO_FREE_PAGES || result == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        result = nvs_flash_init();
    }
    ESP_ERROR_CHECK(result);
    g_audio_queue = xQueueCreate(AUDIO_QUEUE_DEPTH, sizeof(audio_packet_t));
    assert(g_audio_queue);
    oled_init_single(0, 17, 18);
    oled_init_single(1, 19, 20);
    init_i2s(0, I2S_NUM_0, 4, 5, 6);
    init_i2s(1, I2S_NUM_1, 12, 11, 10);
    init_wifi();
    BaseType_t a = xTaskCreatePinnedToCore(microphone_task, "mic12", 6144,
                                            (void *)(uintptr_t)0, 9, NULL, 1);
    BaseType_t b = xTaskCreatePinnedToCore(microphone_task, "mic34", 6144,
                                            (void *)(uintptr_t)1, 9, NULL, 1);
    BaseType_t c = xTaskCreate(tcp_sender_task, "tcp", 6144, NULL, 6, NULL);
    assert(a == pdPASS && b == pdPASS && c == pdPASS);
}
