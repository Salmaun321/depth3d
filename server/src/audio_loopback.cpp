#include "audio_loopback.h"
#include "net_udp.h"

#include <audioclient.h>
#include <mmdeviceapi.h>
#include <ksmedia.h>
#include <wrl/client.h>
#include <cmath>
#include <cstdio>
#include <vector>

using Microsoft::WRL::ComPtr;

void AudioLoopback::start(UdpServer* net) {
    if (run_) return;
    net_ = net;
    run_ = true;
    th_ = std::thread(&AudioLoopback::run, this);
}

void AudioLoopback::stop() {
    if (!run_.exchange(false)) return;
    if (th_.joinable()) th_.join();
}

static inline int16_t toS16(float v) {
    v = v < -1.f ? -1.f : (v > 1.f ? 1.f : v);
    return (int16_t)lrintf(v * 32767.f);
}

void AudioLoopback::run() {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    {
        ComPtr<IMMDeviceEnumerator> en;
        ComPtr<IMMDevice> dev;
        ComPtr<IAudioClient> client;
        ComPtr<IAudioCaptureClient> cap;
        WAVEFORMATEX* fmt = nullptr;

        if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&en))) ||
            FAILED(en->GetDefaultAudioEndpoint(eRender, eConsole, &dev)) ||
            FAILED(dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, (void**)client.GetAddressOf())) ||
            FAILED(client->GetMixFormat(&fmt)) ||
            FAILED(client->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, 200 * 10000, 0, fmt, nullptr)) ||
            FAILED(client->GetService(IID_PPV_ARGS(&cap))) || FAILED(client->Start())) {
            printf("Audio: nao foi possivel capturar o som do Windows (seguindo sem audio).\n");
            if (fmt) CoTaskMemFree(fmt);
            CoUninitialize();
            return;
        }

        bool isFloat = fmt->wFormatTag == WAVE_FORMAT_IEEE_FLOAT;
        if (fmt->wFormatTag == WAVE_FORMAT_EXTENSIBLE)
            isFloat = ((WAVEFORMATEXTENSIBLE*)fmt)->SubFormat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
        const int ch = fmt->nChannels, rate = (int)fmt->nSamplesPerSec, bits = fmt->wBitsPerSample;
        printf("Audio: capturando o som do Windows (%d Hz, %d canais) -> Pico\n", rate, ch);

        const int chunk = rate / 200;  // blocos de 5 ms
        std::vector<int16_t> acc;
        acc.reserve(chunk * 4);

        while (run_) {
            Sleep(3);
            UINT32 n = 0;
            while (SUCCEEDED(cap->GetNextPacketSize(&n)) && n > 0) {
                BYTE* data = nullptr;
                UINT32 frames = 0;
                DWORD flags = 0;
                if (FAILED(cap->GetBuffer(&data, &frames, &flags, nullptr, nullptr))) break;
                const bool silent = (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0;
                for (UINT32 i = 0; i < frames; ++i) {
                    float l = 0.f, r = 0.f;
                    if (!silent) {
                        if (isFloat && bits == 32) {
                            const float* f = (const float*)data + (size_t)i * ch;
                            l = f[0];
                            r = ch > 1 ? f[1] : f[0];
                        } else if (bits == 16) {
                            const int16_t* p = (const int16_t*)data + (size_t)i * ch;
                            l = p[0] / 32768.f;
                            r = (ch > 1 ? p[1] : p[0]) / 32768.f;
                        }
                    }
                    acc.push_back(toS16(l));
                    acc.push_back(toS16(r));
                    if ((int)acc.size() >= chunk * 2) {
                        net_->sendAudio(acc.data(), chunk, 2, rate);
                        acc.clear();
                    }
                }
                cap->ReleaseBuffer(frames);
            }
        }
        client->Stop();
        CoTaskMemFree(fmt);
    }
    CoUninitialize();
}
