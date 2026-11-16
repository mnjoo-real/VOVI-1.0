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
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <fcntl.h>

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
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "esp_err.h"

#define TAG "VoVi"
#define MIC_RATE 16000
#define SAMPLES_PER_PACKET 256
/* ~1 s of audio. A 1024-packet PSRAM queue was tried and made stalls more frequent. */
#define AUDIO_QUEUE_DEPTH 128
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
static volatile bool g_energy_mode;  /* per session: PC replied OKEN instead of OKAY */
static volatile uint32_t g_dropped_packet_count;  /* I2S faults: these still restart the session */
static volatile uint32_t g_overflow_drops;        /* queue overflow: oldest audio dropped, session kept */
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

/* Energy stream (PC answered "OKEN"): instead of PCM, each packet carries the mean square of the
 * 150 Hz high-passed signal of its two channels (2 x float32, normalized to +/-1). This is all the
 * direction estimator needs and cuts Wi-Fi traffic ~37x (1044 -> 28 bytes per packet).
 * 4th-order Butterworth high-pass = two RBJ biquads, matching CPU/pc/filters.py. */
#define AUDIO_KIND_PCM 0
#define AUDIO_KIND_ENERGY 2
#define HIGHPASS_HZ 150.0f
typedef struct { float b0, b1, b2, a1, a2, x1, x2, y1, y2; } biquad_t;
static biquad_t g_highpass[4][2];  /* [mic][section] */

static void highpass_init(void)
{
    const float q[2] = {0.54119610f, 1.30656296f};
    const float w0 = 2.0f * (float)M_PI * HIGHPASS_HZ / MIC_RATE;
    const float c = cosf(w0), s = sinf(w0);
    for (int mic = 0; mic < 4; ++mic) {
        for (int k = 0; k < 2; ++k) {
            const float alpha = s / (2.0f * q[k]), a0 = 1.0f + alpha;
            g_highpass[mic][k] = (biquad_t){(1 + c) / 2 / a0, -(1 + c) / a0, (1 + c) / 2 / a0,
                                            -2 * c / a0, (1 - alpha) / a0, 0, 0, 0, 0};
        }
    }
}

static inline float biquad_run(biquad_t *f, float x)
{
    const float y = f->b0 * x + f->b1 * f->x1 + f->b2 * f->x2 - f->a1 * f->y1 - f->a2 * f->y2;
    f->x2 = f->x1; f->x1 = x; f->y2 = f->y1; f->y1 = y;
    return y;
}

static void pcm_to_energy(audio_packet_t *packet, uint8_t group)
{
    float energy[2];
    for (int ch = 0; ch < 2; ++ch) {
        biquad_t *hp = g_highpass[2 * group + ch];
        float acc = 0;
        for (size_t i = 0; i < packet->h.samples; ++i) {
            const float y = biquad_run(&hp[1], biquad_run(&hp[0], packet->pcm[2 * i + ch] / 32768.0f));
            acc += y * y;
        }
        energy[ch] = acc / packet->h.samples;
    }
    packet->h.kind = AUDIO_KIND_ENERGY;
    memcpy(packet->pcm, energy, sizeof(energy));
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
        if (g_energy_mode)
            pcm_to_energy(&packet, group);
        if (g_socket_connected &&
            xQueueSend(g_audio_queue, &packet, 0) != pdTRUE) {
            /* Wi-Fi stalls of 1-2 s are normal on busy 2.4 GHz. Keep the session (captions and OLED
             * frames share it): drop the oldest audio and go on. The PC sees the gap from
             * sequence/first and handles it. */
            static audio_packet_t discarded[2];
            xQueueReceive(g_audio_queue, &discarded[group], 0);
            if (xQueueSend(g_audio_queue, &packet, 0) != pdTRUE) ++g_overflow_drops;
            if (g_overflow_drops++ % 64 == 0)
                ESP_LOGW(TAG, "Audio queue full; dropping oldest audio (%" PRIu32 " packets so far)",
                         g_overflow_drops);
        }
    }
}

/* ========================================================================
 * TCP socket send/receive. Blocking in these tasks NEVER blocks I2S DMA.
 * ======================================================================== */
#ifdef CONFIG_VOVI_SERIAL_TRANSPORT
/* USB serial transport (venue 2.4 GHz was saturated: TCP sends stalled 10 s at RSSI -49 dBm).
 * The same byte stream goes over UART0; fd SERIAL_FD selects it in send_all/recv_all. */
#include "driver/uart.h"
#define SERIAL_FD (-2)
#define SERIAL_PORT UART_NUM_0
static volatile bool g_serial_stop;  /* set by the sender at session end to release recv_all */
#endif

static bool send_all(int fd, const void *ptr, size_t size)
{
#ifdef CONFIG_VOVI_SERIAL_TRANSPORT
    if (fd == SERIAL_FD)
        return uart_write_bytes(SERIAL_PORT, ptr, size) == (int)size;
#endif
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
#ifdef CONFIG_VOVI_SERIAL_TRANSPORT
    if (fd == SERIAL_FD) {
        uint8_t *q = ptr;
        while (size) {
            int n = uart_read_bytes(SERIAL_PORT, q, size, pdMS_TO_TICKS(200));
            if (n > 0) { q += n; size -= (size_t)n; }
            else if (g_serial_stop) return false;
        }
        return true;
    }
#endif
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
        if (!recv_all(state->socket, &h, sizeof(h))) break;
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

static int connect_pc(bool *energy_mode)
{
#ifdef CONFIG_VOVI_SERIAL_TRANSPORT
    {   /* Send the auth frame; the PC bridge forwards it and answers OKAY/OKEN within 1 s. */
        uint8_t auth[36] = {0};
        memcpy(auth, "VOV1", 4);
        size_t tok_len = strlen(CONFIG_VOVI_AUTH_TOKEN);
        if (tok_len == 0 || tok_len > 32) return -1;
        memcpy(auth + 4, CONFIG_VOVI_AUTH_TOKEN, tok_len);
        uart_flush_input(SERIAL_PORT);
        if (!send_all(SERIAL_FD, auth, sizeof(auth))) return -1;
        char window[4] = {0};
        const int64_t deadline = esp_timer_get_time() + 1000000;
        while (esp_timer_get_time() < deadline) {  /* slide over stray bytes such as "RSET" */
            uint8_t byte;
            if (uart_read_bytes(SERIAL_PORT, &byte, 1, pdMS_TO_TICKS(100)) != 1) continue;
            memmove(window, window + 1, 3);
            window[3] = (char)byte;
            if (!memcmp(window, "OKAY", 4) || !memcmp(window, "OKEN", 4)) {
                *energy_mode = window[3] == 'N';
                return SERIAL_FD;
            }
        }
        return -1;
    }
#endif
    int fd = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    if (fd < 0) return -1;
    struct sockaddr_in target = {0};
    target.sin_family = AF_INET;
    target.sin_port = htons(CONFIG_VOVI_SERVER_PORT);
    if (inet_pton(AF_INET, CONFIG_VOVI_SERVER_IP, &target.sin_addr) != 1) {
        close(fd); return -1;
    }
    /* Windows' firewall silently drops SYNs to a closed port on Public networks, so a blocking
     * connect() waited ~18 s before each retry and a freshly started PC program sat idle that long.
     * Connect non-blocking with a 2 s limit instead. */
    const int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    int result = connect(fd, (struct sockaddr *)&target, sizeof(target));
    if (result != 0 && errno == EINPROGRESS) {
        fd_set writable;
        FD_ZERO(&writable);
        FD_SET(fd, &writable);
        struct timeval limit = {.tv_sec = 2, .tv_usec = 0};
        int error = 0;
        socklen_t length = sizeof(error);
        result = (select(fd + 1, NULL, &writable, NULL, &limit) == 1 &&
                  getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &length) == 0 && error == 0) ? 0 : -1;
    }
    fcntl(fd, F_SETFL, flags);
    if (result != 0) {
        close(fd); return -1;
    }
    const struct timeval send_timeout = {.tv_sec = 10, .tv_usec = 0};  /* PC read timeout is 12 s */
    /* Protect audio continuity if the PC or Wi-Fi stops consuming packets. */
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &send_timeout, sizeof(send_timeout));
    /* Exactly 36 bytes: 4-byte magic and zero-padded 32-byte auth token. */
    uint8_t auth[36] = {0};
    memcpy(auth, "VOV1", 4);
    size_t tok_len = strlen(CONFIG_VOVI_AUTH_TOKEN);
    if (tok_len == 0 || tok_len > 32) { close(fd); return -1; }
    memcpy(auth + 4, CONFIG_VOVI_AUTH_TOKEN, tok_len);
    char reply[4];
    /* OKAY = PCM stream (MIC recording, CPU server STT); OKEN = energy stream (0_RUN direction only). */
    if (!send_all(fd, auth, sizeof(auth)) || !recv_all(fd, reply, sizeof(reply)) ||
        (memcmp(reply, "OKAY", 4) && memcmp(reply, "OKEN", 4))) {
        ESP_LOGE(TAG, "PC rejected authentication/transport");
        close(fd); return -1;
    }
    *energy_mode = memcmp(reply, "OKEN", 4) == 0;
    return fd;
}

static int wifi_rssi(void)
{
    wifi_ap_record_t ap;
    return esp_wifi_sta_get_ap_info(&ap) == ESP_OK ? ap.rssi : 0;
}

static void tcp_sender_task(void *param)
{
    (void)param;
    audio_packet_t packet;
#ifdef CONFIG_VOVI_SERIAL_TRANSPORT
    const bool serial = true;
#else
    const bool serial = false;
#endif
    while (true) {
        if (!serial)
            xEventGroupWaitBits(g_wifi_flags, WIFI_READY, pdFALSE, pdTRUE, portMAX_DELAY);
        bool energy_mode = false;
        int fd = connect_pc(&energy_mode);
        if (fd < 0) {
            ESP_LOGW(TAG, "PC connection failed; retry after 1 second");
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }
        /* Old packets were recorded before this session and cannot be appended. */
        xQueueReset(g_audio_queue);
        const uint32_t start_dropped = g_dropped_packet_count;
        const uint32_t start_overflow = g_overflow_drops;
        display_state_t display_state = {.socket = fd, .alive = true,
                                         .owner = xTaskGetCurrentTaskHandle()};
#ifdef CONFIG_VOVI_SERIAL_TRANSPORT
        g_serial_stop = false;
#endif
        if (xTaskCreate(display_receive_task, "oled_rx", 5120, &display_state, 5, NULL) != pdPASS) {
            if (!serial) close(fd);
            vTaskDelay(pdMS_TO_TICKS(1000)); continue;
        }
        g_energy_mode = energy_mode;  /* set before producers may queue for this session */
        g_socket_connected = true;
        ESP_LOGI(TAG, "Authenticated to PC; transmitting %s (RSSI %d dBm)",
                 energy_mode ? "per-mic energy" : "stereo PCM", wifi_rssi());
        UBaseType_t max_queued = 0;
        uint32_t slow_sends = 0, empty_waits = 0;
        while (display_state.alive &&
               (serial || (xEventGroupGetBits(g_wifi_flags) & WIFI_READY)) &&
               g_dropped_packet_count == start_dropped) {
            if (xQueueReceive(g_audio_queue, &packet, pdMS_TO_TICKS(200)) != pdTRUE) {
                /* Nothing queued for 200 ms: the stall is in audio production, not in the network. */
                ++empty_waits;
                ESP_LOGW(TAG, "diag: no audio packet for 200 ms (I2S producer stalled?)");
                continue;
            }
            UBaseType_t queued = uxQueueMessagesWaiting(g_audio_queue);
            if (queued > max_queued) max_queued = queued;
            size_t nbytes = sizeof(audio_header_t) + (packet.h.kind == AUDIO_KIND_ENERGY
                ? 2 * sizeof(float) : (size_t)packet.h.samples * 2 * sizeof(int16_t));
            int64_t started = esp_timer_get_time();
            bool sent = send_all(fd, &packet, nbytes);
            int64_t took_ms = (esp_timer_get_time() - started) / 1000;
            if (took_ms >= 200) {
                /* Queue backlog + slow send() points at Wi-Fi/TCP/PC receive; low RSSI points at the radio. */
                ++slow_sends;
                ESP_LOGW(TAG, "diag: send took %lld ms, queued=%u, RSSI %d dBm",
                         (long long)took_ms, (unsigned)uxQueueMessagesWaiting(g_audio_queue), wifi_rssi());
            }
            if (!sent) {
                ESP_LOGW(TAG, "TCP send failed (errno=%d); ending session", errno);
                break;
            }
        }
        ESP_LOGI(TAG, "diag: session stats max_queued=%u slow_sends=%" PRIu32 " empty_waits=%" PRIu32
                 " i2s_faults=%" PRIu32 " overflow_drops=%" PRIu32 " RSSI %d dBm", (unsigned)max_queued,
                 slow_sends, empty_waits, g_dropped_packet_count - start_dropped,
                 g_overflow_drops - start_overflow, wifi_rssi());
        if (!display_state.alive)
            ESP_LOGW(TAG, "PC closed the connection or sent invalid data; ending session");
        if (!serial && !(xEventGroupGetBits(g_wifi_flags) & WIFI_READY))
            ESP_LOGW(TAG, "Wi-Fi lost; ending session");
        g_socket_connected = false;
        display_state.alive = false;
#ifdef CONFIG_VOVI_SERIAL_TRANSPORT
        g_serial_stop = true;  /* recv_all on UART returns within 200 ms */
#endif
        if (!serial)
            shutdown(fd, SHUT_RDWR); /* Unblocks OLED task's recv(). */
        /* Receiver uses stack-owned state. It must terminate before reconnect. */
        if (ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(3000)) == 0) {
            ESP_LOGE(TAG, "OLED receiver did not exit; stopping to avoid use-after-free");
            abort();
        }
        if (!serial)
            close(fd);
        ESP_LOGW(TAG, "Session ended; re-opening with clean audio boundary");
        vTaskDelay(pdMS_TO_TICKS(500));
    }
}

void app_main(void)
{
    ESP_LOGI(TAG, "VoVi 4MIC/2OLED firmware; ESP-IDF 5.4.x; TCP wire v1");
#ifdef CONFIG_VOVI_SERIAL_TRANSPORT
    ESP_LOGI(TAG, "USB serial transport at %d baud; Wi-Fi off; logging silenced from here", CONFIG_VOVI_SERIAL_BAUD);
    vTaskDelay(pdMS_TO_TICKS(50));  /* let that line leave at the console baud */
    esp_log_level_set("*", ESP_LOG_NONE);  /* UART0 now carries only the binary protocol */
    const uart_config_t serial_config = {
        .baud_rate = CONFIG_VOVI_SERIAL_BAUD, .data_bits = UART_DATA_8_BITS, .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1, .flow_ctrl = UART_HW_FLOWCTRL_DISABLE, .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_driver_install(SERIAL_PORT, 8192, 16384, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(SERIAL_PORT, &serial_config));
    /* Route RX explicitly: with only the console set up, bytes from the PC never reached the driver. */
    ESP_ERROR_CHECK(uart_set_pin(SERIAL_PORT, 43, 44, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
#else
    if (!strlen(CONFIG_VOVI_WIFI_SSID) ||
        !strcmp(CONFIG_VOVI_AUTH_TOKEN, "CHANGE_ME_BEFORE_USE")) {
        ESP_LOGE(TAG, "Set Wi-Fi and token in `idf.py menuconfig` -> VoVi device settings");
        return;
    }
#endif
    esp_err_t result = nvs_flash_init();
    if (result == ESP_ERR_NVS_NO_FREE_PAGES || result == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        result = nvs_flash_init();
    }
    ESP_ERROR_CHECK(result);
    g_audio_queue = xQueueCreate(AUDIO_QUEUE_DEPTH, sizeof(audio_packet_t));
    assert(g_audio_queue);
    highpass_init();
    oled_init_single(0, 17, 18);
    oled_init_single(1, 19, 20);
    init_i2s(0, I2S_NUM_0, 4, 5, 6);
    init_i2s(1, I2S_NUM_1, 12, 11, 10);
#ifndef CONFIG_VOVI_SERIAL_TRANSPORT
    init_wifi();
#endif
    BaseType_t a = xTaskCreatePinnedToCore(microphone_task, "mic12", 6144,
                                            (void *)(uintptr_t)0, 9, NULL, 1);
    BaseType_t b = xTaskCreatePinnedToCore(microphone_task, "mic34", 6144,
                                            (void *)(uintptr_t)1, 9, NULL, 1);
    BaseType_t c = xTaskCreate(tcp_sender_task, "tcp", 6144, NULL, 6, NULL);
    assert(a == pdPASS && b == pdPASS && c == pdPASS);
}
