
#include <jni.h>
#include <android/log.h>

#include <dlfcn.h>

#if defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#ifndef HWCAP2_BF16
#define HWCAP2_BF16 (1UL << 14)
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "transcribe.h"
#include "audiocpp.h"
#include "silero_vad.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#define TAG "ScribTranscribe"
#define UNUSED(x) (void)(x)

static void bridge_log(transcribe_log_level level, const char *msg, void *user) {
    UNUSED(user);
    if (msg == nullptr) {
        return;
    }
    int priority = ANDROID_LOG_INFO;
    if (level == TRANSCRIBE_LOG_LEVEL_ERROR) {
        priority = ANDROID_LOG_ERROR;
    } else if (level == TRANSCRIBE_LOG_LEVEL_WARN) {
        priority = ANDROID_LOG_WARN;
    } else if (level == TRANSCRIBE_LOG_LEVEL_DEBUG) {
        priority = ANDROID_LOG_DEBUG;
    }
    __android_log_write(priority, TAG, msg);
}

static void load_cpu_backend() {
    static bool logging_set = false;
    if (!logging_set) {
        logging_set = true;
        transcribe_log_set(bridge_log, nullptr);
    }

    static const char *const base_backends[] = {
            "libggml-cpu-android_armv8.2_2.so",
            "libggml-cpu-android_armv8.0_1.so",
    };

    const char *const *backends = base_backends;
    size_t backend_count = sizeof(base_backends) / sizeof(base_backends[0]);

#if defined(__aarch64__)
    static const char *const i8mm_backends[] = {
            "libggml-cpu-android_armv8.6_1.so",
            base_backends[0],
            base_backends[1],
    };
    unsigned long caps2 = getauxval(AT_HWCAP2);
    if ((caps2 & (HWCAP2_I8MM | HWCAP2_BF16)) == (HWCAP2_I8MM | HWCAP2_BF16)) {
        backends = i8mm_backends;
        backend_count = sizeof(i8mm_backends) / sizeof(i8mm_backends[0]);
        __android_log_print(ANDROID_LOG_INFO, TAG, "CPU reports i8mm and bf16, trying the matmul backend first");
    }
#endif

    if (ggml_backend_reg_count() > 0) {
        return;
    }
    for (size_t i = 0; i < backend_count; ++i) {
        if (ggml_backend_load(backends[i]) != nullptr) {
            __android_log_print(ANDROID_LOG_INFO, TAG, "Loaded cpu backend %s", backends[i]);
            return;
        }
        const char *why = dlerror();
        __android_log_print(ANDROID_LOG_WARN, TAG, "Could not load %s: %s", backends[i], why == nullptr ? "?" : why);
    }
    __android_log_write(ANDROID_LOG_WARN, TAG, "Found no loadable cpu backend");
}

namespace {

struct loaded_model {
    transcribe_model                   *model = nullptr;
    audiocpp_model                     *audio_model = nullptr;

    ~loaded_model() { audiocpp_model_free(audio_model); }
    std::string                         arch;
    std::string                         variant;
    std::vector<std::string>            languages;
    std::vector<std::string>            translate_targets;
    int64_t                             max_audio_ms = 0;
    bool                                streaming = false;
    bool                                translate = false;
    bool                                language_detect = false;
    bool                                context_prompt = false;
    bool                                long_form = false;
    transcribe_timestamp_kind           max_timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
};

struct live_session {
    transcribe_session *session = nullptr;
    audiocpp_session *audio_session = nullptr;
    audiocpp_result *audio_result = nullptr;
    audiocpp_event *audio_event = nullptr;
    void *audio_abort = nullptr;
    std::string audio_text;
    int64_t audio_frames = 0;
    int audio_revision = 0;
    bool audio_active = false;
    bool audio_aborted = false;

    ~live_session() {
        audiocpp_event_free(audio_event);
        audiocpp_result_free(audio_result);
        audiocpp_session_free(audio_session);
    }
};

struct abort_flag {
    std::atomic<bool> cancelled{false};
};

std::string to_std(JNIEnv *env, jstring value) {
    if (value == nullptr) {
        return std::string();
    }
    const char *chars = env->GetStringUTFChars(value, nullptr);
    std::string out(chars == nullptr ? "" : chars);
    if (chars != nullptr) {
        env->ReleaseStringUTFChars(value, chars);
    }
    return out;
}

jstring from_std(JNIEnv *env, const std::string &value) {
    return value.empty() ? nullptr : env->NewStringUTF(value.c_str());
}

std::string to_std_or_empty(JNIEnv *env, jstring value) {
    return value == nullptr ? std::string() : to_std(env, value);
}

void read_capabilities(loaded_model *out) {
    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    if (transcribe_model_get_capabilities(out->model, &caps) != TRANSCRIBE_OK) {
        return;
    }
    out->max_audio_ms = caps.max_audio_ms;
    out->streaming = caps.supports_streaming;
    out->translate = caps.supports_translate;
    out->language_detect = caps.supports_language_detect;
    out->max_timestamps = caps.max_timestamp_kind;
    for (int i = 0; i < caps.n_languages && caps.languages != nullptr; ++i) {
        if (caps.languages[i] != nullptr) {
            out->languages.emplace_back(caps.languages[i]);
        }
    }
    for (int i = 0; i < caps.n_translate_target_languages && caps.translate_target_languages != nullptr; ++i) {
        if (caps.translate_target_languages[i] != nullptr) {
            out->translate_targets.emplace_back(caps.translate_target_languages[i]);
        }
    }
    out->context_prompt = transcribe_model_supports(out->model, TRANSCRIBE_FEATURE_CONTEXT_PROMPT);
    out->long_form = transcribe_model_supports(out->model, TRANSCRIBE_FEATURE_LONG_FORM);
}

bool abort_reached(void *user) {
    auto *flag = static_cast<abort_flag *>(user);
    return flag != nullptr && flag->cancelled.load();
}

void fill_run_params(const loaded_model *meta, transcribe_run_params *params,
                     const std::string &language, const std::string &prompt, int task) {
    transcribe_run_params_init(params);
    if (task == 1 && meta != nullptr && meta->translate) {
        params->task = TRANSCRIBE_TASK_TRANSLATE;
    }
    if (!language.empty()) {
        params->language = language.c_str();
    }
    if (!prompt.empty() && (meta == nullptr || meta->context_prompt)) {
        params->prompt = prompt.c_str();
    }
    if (meta == nullptr || meta->max_timestamps == TRANSCRIBE_TIMESTAMPS_NONE) {
        params->timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
    } else if (meta->max_timestamps >= TRANSCRIBE_TIMESTAMPS_WORD) {
        params->timestamps = TRANSCRIBE_TIMESTAMPS_WORD;
    } else {
        params->timestamps = TRANSCRIBE_TIMESTAMPS_SEGMENT;
    }
}

void throw_status(JNIEnv *env, const char *what, transcribe_status status) {
    char message[512];
    snprintf(message, sizeof(message), "%s: %s (%d)", what, transcribe_status_string(status),
             static_cast<int>(status));
    env->ThrowNew(env->FindClass("java/lang/RuntimeException"), message);
}

// audio.cpp GGUFs embed their model contract; the filename is not an identifier.
bool is_audio_gigaam(const gguf_context *ctx) {
    const int64_t key = gguf_find_key(ctx, "audiocpp.model_spec.family");
    return key >= 0 && gguf_get_kv_type(ctx, key) == GGUF_TYPE_STRING &&
           std::strcmp(gguf_get_val_str(ctx, key), "gigaam_asr") == 0;
}

bool is_audio_gigaam(const std::string &path) {
    gguf_init_params params = {true, nullptr};
    gguf_context *ctx = gguf_init_from_file(path.c_str(), params);
    if (ctx == nullptr) {
        return false;
    }
    const bool matches = is_audio_gigaam(ctx);
    gguf_free(ctx);
    return matches;
}

bool audio_check(JNIEnv *env, audiocpp_status status, const char *what) {
    if (status == AUDIOCPP_OK) {
        return true;
    }
    // Capture the thread-local detail before any other audio.cpp call.
    const std::string detail = audiocpp_last_error();
    const std::string message = std::string(what) + ": " +
            audiocpp_status_string(status) + " (" + std::to_string(status) + "): " + detail;
    env->ThrowNew(env->FindClass(status == AUDIOCPP_ERR_OUT_OF_MEMORY
                               ? "java/lang/OutOfMemoryError" : "java/lang/RuntimeException"),
                  message.c_str());
    return false;
}

void audio_clear_results(live_session *live) {
    audiocpp_event_free(live->audio_event);
    live->audio_event = nullptr;
    audiocpp_result_free(live->audio_result);
    live->audio_result = nullptr;
    live->audio_abort = nullptr;
    live->audio_text.clear();
    live->audio_frames = 0;
    live->audio_revision = 0;
    live->audio_active = false;
    live->audio_aborted = false;
}

bool audio_reset(JNIEnv *env, live_session *live) {
    audio_clear_results(live);
    return audio_check(env, audiocpp_stream_reset(live->audio_session), "reset GigaAM stream");
}

int audio_failure(JNIEnv *env, live_session *live, audiocpp_status status, const char *what) {
    audio_check(env, status, what);
    audio_clear_results(live);
    // Preserve the original error if cleanup also fails.
    audiocpp_stream_reset(live->audio_session);
    return TRANSCRIBE_ERR_BACKEND;
}

bool audio_cancelled(JNIEnv *env, live_session *live) {
    if (live->audio_aborted) {
        return true;
    }
    if (!abort_reached(live->audio_abort)) {
        return false;
    }
    audio_reset(env, live);
    live->audio_aborted = true;
    return true;
}

bool read_pcm(JNIEnv *env, jobject buffer, jint samples, const float **pcm) {
    if (buffer == nullptr || samples < 0 ||
        !env->IsInstanceOf(buffer, env->FindClass("java/nio/ByteBuffer")) ||
        env->GetDirectBufferCapacity(buffer) <
                static_cast<jlong>(samples) * static_cast<jlong>(sizeof(float))) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),
                      "expected a direct ByteBuffer containing sampleCount float32 samples");
        return false;
    }
    *pcm = static_cast<const float *>(env->GetDirectBufferAddress(buffer));
    if ((samples > 0 && *pcm == nullptr) ||
        reinterpret_cast<uintptr_t>(*pcm) % alignof(float) != 0) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),
                      "buffer is not direct or float32-aligned");
        return false;
    }
    return true;
}

int audio_begin(JNIEnv *env, live_session *live, const std::string &language, int task, void *flag) {
    if (!audio_reset(env, live)) {
        return TRANSCRIBE_ERR_BACKEND;
    }
    live->audio_abort = flag;
    if (audio_cancelled(env, live)) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    if (task != 0 || (!language.empty() && language != "auto" && language != "ru" && language != "en")) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),
                      "GigaAM supports transcription in ru/en, not translation");
        return task != 0 ? TRANSCRIBE_ERR_UNSUPPORTED_TASK : TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    std::unique_ptr<audiocpp_request, decltype(&audiocpp_request_free)>
            request(audiocpp_request_create(), audiocpp_request_free);
    if (request == nullptr) {
        return audio_failure(env, live, AUDIOCPP_ERR_OUT_OF_MEMORY, "create GigaAM request");
    }
    audiocpp_status status = audiocpp_request_set_option(request.get(), "return_timestamps", "true");
    if (status == AUDIOCPP_OK && !language.empty() && language != "auto") {
        status = audiocpp_request_set_option(request.get(), "language", language.c_str());
    }
    if (status == AUDIOCPP_OK) {
        status = audiocpp_stream_start(live->audio_session, request.get());
    }
    if (status != AUDIOCPP_OK) {
        return audio_failure(env, live, status, "begin GigaAM stream");
    }
    live->audio_active = true;
    return audio_cancelled(env, live) ? TRANSCRIBE_ERR_ABORTED : TRANSCRIBE_OK;
}

int audio_feed(JNIEnv *env, live_session *live, const float *pcm, jint samples) {
    if (audio_cancelled(env, live)) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    if (!live->audio_active) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), "GigaAM stream is not active");
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    // The C ABI has no abort callback. Never give it a full-file inference:
    // at most 320 ms can be queued between cancellation checks.
    constexpr int chunk_frames = 16000 * 320 / 1000;
    for (int offset = 0; offset < samples;) {
        if (audio_cancelled(env, live)) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        const int count = std::min(chunk_frames, samples - offset);
        for (int i = 0; i < count; ++i) {
            if (!std::isfinite(pcm[offset + i])) {
                audio_reset(env, live);
                if (!env->ExceptionCheck()) {
                    env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "non-finite PCM sample");
                }
                return TRANSCRIBE_ERR_INVALID_ARG;
            }
        }
        audiocpp_event *event = nullptr;
        const auto status = audiocpp_stream_push(live->audio_session, pcm + offset, count,
                                                16000, 1, live->audio_frames, &event);
        if (status != AUDIOCPP_OK) {
            audiocpp_event_free(event);
            return audio_failure(env, live, status, "feed GigaAM stream");
        }
        live->audio_frames += count;
        offset += count;
        if (audio_cancelled(env, live)) {
            audiocpp_event_free(event);
            return TRANSCRIBE_ERR_ABORTED;
        }
        const auto *view = audiocpp_event_as_result(event);
        const char *delta = nullptr;
        const auto text_status = audiocpp_result_text(view, &delta, nullptr);
        if (text_status != AUDIOCPP_OK && text_status != AUDIOCPP_ERR_NOT_AVAILABLE) {
            // Capture the error before freeing the producing event.
            const int result = audio_failure(env, live, text_status, "read GigaAM event");
            audiocpp_event_free(event);
            return result;
        }
        const bool text_changed = delta != nullptr && delta[0] != '\0';
        if (text_changed) {
            live->audio_text += delta;
        }
        // GigaAM events contain text deltas but cumulative completed words.
        // Empty events between encoder chunks must not erase the last snapshot.
        if (text_changed || audiocpp_result_word_count(view) > 0) {
            audiocpp_event_free(live->audio_event);
            live->audio_event = event;
            ++live->audio_revision;
        } else {
            audiocpp_event_free(event);
        }
    }
    return TRANSCRIBE_OK;
}

int audio_finish(JNIEnv *env, live_session *live) {
    if (audio_cancelled(env, live)) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    if (!live->audio_active) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), "GigaAM stream is not active");
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    // Flush the final partial encoder chunk, including sub-320 ms inputs.
    const auto status = audiocpp_stream_finish(live->audio_session, &live->audio_result);
    if (status != AUDIOCPP_OK) {
        return audio_failure(env, live, status, "finish GigaAM stream");
    }
    if (audio_cancelled(env, live)) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const char *text = nullptr;
    const auto text_status = audiocpp_result_text(live->audio_result, &text, nullptr);
    if (text_status != AUDIOCPP_OK && text_status != AUDIOCPP_ERR_NOT_AVAILABLE) {
        return audio_failure(env, live, text_status, "read GigaAM result");
    }
    live->audio_text = text == nullptr ? "" : text;
    audiocpp_event_free(live->audio_event);
    live->audio_event = nullptr;
    live->audio_active = false;
    live->audio_abort = nullptr;
    ++live->audio_revision;
    return TRANSCRIBE_OK;
}

const audiocpp_result *audio_view(const live_session *live) {
    return live->audio_result != nullptr ? live->audio_result : audiocpp_event_as_result(live->audio_event);
}

int segment_count(const live_session *live) {
    if (live == nullptr) return 0;
    return live->audio_session == nullptr ? transcribe_n_segments(live->session)
                                         : (live->audio_text.empty() ? 0 : 1);
}

int word_count(const live_session *live) {
    if (live == nullptr) return 0;
    return live->audio_session == nullptr ? transcribe_n_words(live->session)
                                         : static_cast<int>(audiocpp_result_word_count(audio_view(live)));
}

bool get_segment(const live_session *live, int index, transcribe_segment *segment) {
    if (live->audio_session == nullptr) {
        return transcribe_get_segment(live->session, index, segment) == TRANSCRIBE_OK;
    }
    if (index != 0 || live->audio_text.empty()) return false;
    // Without endpoint VAD, GigaAM returns one utterance and word timestamps,
    // not speech segments. Preserve that utterance rather than dropping text.
    segment->text = live->audio_text.c_str();
    segment->t0_ms = 0;
    segment->t1_ms = live->audio_frames / 16;
    segment->first_word = 0;
    segment->n_words = word_count(live);
    return true;
}

bool get_word(JNIEnv *env, const live_session *live, int index, transcribe_word *word) {
    if (live->audio_session == nullptr) {
        return transcribe_get_word(live->session, index, word) == TRANSCRIBE_OK;
    }
    if (index < 0 || index >= word_count(live)) return false;
    int64_t start = 0, end = 0;
    if (!audio_check(env, audiocpp_result_word(audio_view(live), index, &word->text,
                                              &start, &end, nullptr), "read GigaAM word")) {
        return false;
    }
    word->t0_ms = std::max<int64_t>(0, std::min(start, live->audio_frames)) / 16;
    word->t1_ms = std::max<int64_t>(0, std::min(end, live->audio_frames)) / 16;
    return true;
}

}

extern "C" {

JNIEXPORT jstring JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeInit(JNIEnv *env, jclass) {
    load_cpu_backend();
    char info[256];
    snprintf(info, sizeof(info), "transcribe.cpp %s (%s), %d backend(s)",
             transcribe_version(), transcribe_version_commit(), ggml_backend_reg_count());
    return env->NewStringUTF(info);
}

JNIEXPORT jlong JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeVadOpen(JNIEnv *env, jobject, jstring path, jint threads) {
    load_cpu_backend();
    const std::string file = to_std(env, path);
    vad_context *vad = vad_open(file.c_str(), threads);
    if (vad == nullptr) {
        env->ThrowNew(env->FindClass("java/lang/RuntimeException"),
                      ("Couldn't load the silence-skipping model " + file).c_str());
        return 0;
    }
    return reinterpret_cast<jlong>(vad);
}

JNIEXPORT void JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeVadClose(JNIEnv *, jobject, jlong vadPtr) {
    vad_close(reinterpret_cast<vad_context *>(vadPtr));
}

JNIEXPORT jlongArray JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeVadSpans(JNIEnv *env, jobject, jlong vadPtr,
                                                                       jobject buffer, jint sampleCount,
                                                                       jfloat threshold, jint minSpeechMs,
                                                                       jint minSilenceMs, jint speechPadMs) {
    auto *vad = reinterpret_cast<vad_context *>(vadPtr);
    if (vad == nullptr || buffer == nullptr) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "no vad model or buffer");
        return env->NewLongArray(0);
    }
    const auto *pcm = static_cast<const float *>(env->GetDirectBufferAddress(buffer));
    if (pcm == nullptr) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "buffer is not direct");
        return env->NewLongArray(0);
    }
    vad_params params;
    params.threshold = threshold;
    params.min_speech_duration_ms = minSpeechMs;
    params.min_silence_duration_ms = minSilenceMs;
    params.speech_pad_ms = speechPadMs;
    std::vector<std::pair<int64_t, int64_t>> spans;
    if (!vad_spans(vad, pcm, sampleCount, params, spans)) {
        env->ThrowNew(env->FindClass("java/lang/RuntimeException"), "The silence-skipping model failed");
        return env->NewLongArray(0);
    }
    std::vector<jlong> flat;
    flat.reserve(spans.size() * 2);
    for (const auto &span : spans) {
        flat.push_back(static_cast<jlong>(span.first));
        flat.push_back(static_cast<jlong>(span.second));
    }
    jlongArray out = env->NewLongArray(static_cast<jsize>(flat.size()));
    env->SetLongArrayRegion(out, 0, static_cast<jsize>(flat.size()), flat.data());
    return out;
}

JNIEXPORT jstring JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeStatusString(JNIEnv *env, jobject, jint status) {
    return env->NewStringUTF(transcribe_status_string(static_cast<transcribe_status>(status)));
}

JNIEXPORT jboolean JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeModelUsesVad(JNIEnv *env, jobject, jstring path) {
    const std::string file = to_std(env, path);
    gguf_init_params params = {/*no_alloc =*/ true, /*ctx =*/ nullptr};
    gguf_context *ctx = gguf_init_from_file(file.c_str(), params);
    if (ctx == nullptr) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "%s is not a gguf file; treating it as whisper", file.c_str());
        return JNI_TRUE;
    }
    const int64_t key = gguf_find_key(ctx, "general.architecture");
    const char *arch = key < 0 || gguf_get_kv_type(ctx, key) != GGUF_TYPE_STRING
                       ? nullptr : gguf_get_val_str(ctx, key);
    const bool uses_vad = !is_audio_gigaam(ctx) &&
                         (arch == nullptr || std::strcmp(arch, "parakeet") != 0);
    if (arch != nullptr) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "%s is %s", file.c_str(), arch);
    }
    gguf_free(ctx);
    return uses_vad ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jlong JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeModelLoad(JNIEnv *env, jobject, jstring path) {
    load_cpu_backend();
    const std::string file = to_std(env, path);
    if (is_audio_gigaam(file)) {
        std::unique_ptr<loaded_model> held(new (std::nothrow) loaded_model());
        if (held == nullptr) {
            env->ThrowNew(env->FindClass("java/lang/OutOfMemoryError"), "model holder");
            return 0;
        }
        audiocpp_registry *registry = nullptr;
        if (!audio_check(env, audiocpp_registry_create(nullptr, &registry), "create audio.cpp registry")) {
            return 0;
        }
        const audiocpp_model_config config = {"gigaam_asr", nullptr, nullptr, nullptr};
        const bool loaded = audio_check(env,
                audiocpp_model_load(registry, file.c_str(), &config, nullptr, &held->audio_model),
                "load GigaAM model");
        audiocpp_registry_free(registry);
        if (!loaded) return 0;
        held->arch = "gigaam";
        held->variant = "v4-rnnt";
        held->streaming = audiocpp_model_supports(held->audio_model, "asr", "streaming") != 0;
        held->long_form = true;
        held->max_timestamps = TRANSCRIBE_TIMESTAMPS_WORD;
        for (size_t i = 0; i < audiocpp_model_language_count(held->audio_model); ++i) {
            const char *language = nullptr;
            if (!audio_check(env, audiocpp_model_language(held->audio_model, i, &language),
                             "read GigaAM language")) return 0;
            held->languages.emplace_back(language);
        }
        return reinterpret_cast<jlong>(held.release());
    }
    transcribe_model *model = nullptr;
    transcribe_model_load_params params;
    transcribe_model_load_params_init(&params);
    params.backend = TRANSCRIBE_BACKEND_CPU;
    const transcribe_status status = transcribe_model_load_file(file.c_str(), &params, &model);
    if (status != TRANSCRIBE_OK) {
        throw_status(env, "load model", status);
        return 0;
    }
    auto *held = new (std::nothrow) loaded_model();
    if (held == nullptr) {
        transcribe_model_free(model);
        env->ThrowNew(env->FindClass("java/lang/OutOfMemoryError"), "model holder");
        return 0;
    }
    held->model = model;
    const char *arch = transcribe_model_arch_string(model);
    const char *variant = transcribe_model_variant_string(model);
    if (arch != nullptr) {
        held->arch = arch;
    }
    if (variant != nullptr) {
        held->variant = variant;
    }
    read_capabilities(held);
    return reinterpret_cast<jlong>(held);
}

JNIEXPORT void JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeModelFree(JNIEnv *, jobject, jlong ptr) {
    auto *held = reinterpret_cast<loaded_model *>(ptr);
    if (held == nullptr) {
        return;
    }
    transcribe_model_free(held->model);
    delete held;
}

JNIEXPORT jstring JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeModelArch(JNIEnv *env, jobject, jlong ptr) {
    auto *held = reinterpret_cast<loaded_model *>(ptr);
    return held == nullptr ? nullptr : from_std(env, held->arch);
}

JNIEXPORT jstring JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeModelVariant(JNIEnv *env, jobject, jlong ptr) {
    auto *held = reinterpret_cast<loaded_model *>(ptr);
    return held == nullptr ? nullptr : from_std(env, held->variant);
}

JNIEXPORT jstring JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeModelBackend(JNIEnv *env, jobject, jlong ptr) {
    auto *held = reinterpret_cast<loaded_model *>(ptr);
    if (held == nullptr) {
        return nullptr;
    }
    if (held->audio_model != nullptr) {
        return env->NewStringUTF("cpu");
    }
    const char *backend = transcribe_model_backend(held->model);
    return backend == nullptr ? nullptr : env->NewStringUTF(backend);
}

JNIEXPORT jobjectArray JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeModelLanguages(JNIEnv *env, jobject, jlong ptr) {
    auto *held = reinterpret_cast<loaded_model *>(ptr);
    if (held == nullptr) {
        return nullptr;
    }
    jclass string_class = env->FindClass("java/lang/String");
    jobjectArray out = env->NewObjectArray(static_cast<jsize>(held->languages.size()), string_class, nullptr);
    for (size_t i = 0; i < held->languages.size(); ++i) {
        jstring item = env->NewStringUTF(held->languages[i].c_str());
        env->SetObjectArrayElement(out, static_cast<jsize>(i), item);
        env->DeleteLocalRef(item);
    }
    return out;
}

JNIEXPORT jint JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeModelFlags(JNIEnv *, jobject, jlong ptr) {
    auto *held = reinterpret_cast<loaded_model *>(ptr);
    if (held == nullptr) {
        return 0;
    }
    jint flags = 0;
    if (held->streaming) {
        flags |= 1;
    }
    if (held->translate) {
        flags |= 2;
    }
    if (held->language_detect) {
        flags |= 4;
    }
    if (held->context_prompt) {
        flags |= 8;
    }
    if (held->long_form) {
        flags |= 16;
    }
    return flags;
}

JNIEXPORT jlong JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeModelMaxAudioMs(JNIEnv *, jobject, jlong ptr) {
    auto *held = reinterpret_cast<loaded_model *>(ptr);
    return held == nullptr ? 0 : static_cast<jlong>(held->max_audio_ms);
}

JNIEXPORT jlong JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeSessionOpen(JNIEnv *env, jobject, jlong modelPtr, jint threads,
                                                            jint n_ctx) {
    auto *held = reinterpret_cast<loaded_model *>(modelPtr);
    if (held == nullptr) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), "no model");
        return 0;
    }
    if (held->audio_model != nullptr) {
        std::unique_ptr<live_session> live(new (std::nothrow) live_session());
        if (live == nullptr) {
            env->ThrowNew(env->FindClass("java/lang/OutOfMemoryError"), "session holder");
            return 0;
        }
        std::unique_ptr<audiocpp_options, decltype(&audiocpp_options_free)>
                options(audiocpp_options_create(), audiocpp_options_free);
        if (options == nullptr) {
            audio_check(env, AUDIOCPP_ERR_OUT_OF_MEMORY, "create GigaAM session options");
            return 0;
        }
        if (!audio_check(env, audiocpp_options_set(options.get(), "gigaam_asr.head", "e2e"),
                         "set GigaAM head") ||
            !audio_check(env, audiocpp_options_set(options.get(), "gigaam_asr.future_context_ms", "320"),
                         "set GigaAM future context")) return 0;
        const audiocpp_backend_config backend = {"cpu", 0, threads};
        if (!audio_check(env, audiocpp_session_create(held->audio_model, "asr", "streaming",
                &backend, options.get(), &live->audio_session), "open GigaAM session")) return 0;
        return reinterpret_cast<jlong>(live.release());
    }
    transcribe_session_params params;
    transcribe_session_params_init(&params);
    params.n_threads = threads;
    params.n_ctx = n_ctx;
    transcribe_session *session = nullptr;
    const transcribe_status status = transcribe_session_init(held->model, &params, &session);
    if (status != TRANSCRIBE_OK) {
        throw_status(env, "open session", status);
        return 0;
    }
    auto *live = new (std::nothrow) live_session();
    if (live == nullptr) {
        transcribe_session_free(session);
        env->ThrowNew(env->FindClass("java/lang/OutOfMemoryError"), "session holder");
        return 0;
    }
    live->session = session;
    return reinterpret_cast<jlong>(live);
}

JNIEXPORT void JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeSessionClose(JNIEnv *, jobject, jlong ptr) {
    auto *live = reinterpret_cast<live_session *>(ptr);
    if (live == nullptr) {
        return;
    }
    transcribe_session_free(live->session);
    delete live;
}

JNIEXPORT void JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeSessionAttachAbort(JNIEnv *, jobject, jlong sessionPtr,
                                                                  jlong flagPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    if (live == nullptr) {
        return;
    }
    if (live->audio_session != nullptr) {
        live->audio_abort = reinterpret_cast<void *>(flagPtr);
        return;
    }
    transcribe_set_abort_callback(live->session, abort_reached, reinterpret_cast<void *>(flagPtr));
}

JNIEXPORT jint JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeRun(JNIEnv *env, jobject, jlong sessionPtr, jlong modelPtr,
                                                    jobject buffer, jint sampleCount, jstring language,
                                                    jstring prompt, jint task, jlong flagPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    auto *held = reinterpret_cast<loaded_model *>(modelPtr);
    if (live == nullptr) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "no session");
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const float *pcm = nullptr;
    if (live->audio_session != nullptr) {
        const int status = audio_begin(env, live, to_std_or_empty(env, language), task,
                                       reinterpret_cast<void *>(flagPtr));
        if (status != TRANSCRIBE_OK) return status;
        if (!read_pcm(env, buffer, sampleCount, &pcm)) {
            audio_clear_results(live);
            audiocpp_stream_reset(live->audio_session);
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        const int fed = audio_feed(env, live, pcm, sampleCount);
        return fed == TRANSCRIBE_OK ? audio_finish(env, live) : fed;
    }
    if (!read_pcm(env, buffer, sampleCount, &pcm)) return TRANSCRIBE_ERR_INVALID_ARG;
    transcribe_set_abort_callback(live->session, abort_reached, reinterpret_cast<void *>(flagPtr));
    transcribe_run_params params;
    const auto lang = to_std_or_empty(env, language);
    const auto context = to_std_or_empty(env, prompt);
    fill_run_params(held, &params, lang, context, task);
    return static_cast<jint>(transcribe_run(live->session, pcm, sampleCount, &params));
}

JNIEXPORT jstring JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeFullText(JNIEnv *env, jobject, jlong sessionPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    if (live == nullptr) {
        return nullptr;
    }
    if (live->audio_session != nullptr) {
        return from_std(env, live->audio_text);
    }
    const char *text = transcribe_full_text(live->session);
    return text == nullptr ? nullptr : env->NewStringUTF(text);
}

JNIEXPORT jstring JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeDetectedLanguage(JNIEnv *env, jobject, jlong sessionPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    if (live == nullptr || live->audio_session != nullptr) {
        return nullptr;
    }
    const char *language = transcribe_detected_language(live->session);
    return language == nullptr ? nullptr : env->NewStringUTF(language);
}

JNIEXPORT jint JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeSegmentCount(JNIEnv *, jobject, jlong sessionPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    return segment_count(live);
}

JNIEXPORT jstring JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeSegmentText(JNIEnv *env, jobject, jlong sessionPtr, jint index) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    if (live == nullptr) {
        return nullptr;
    }
    transcribe_segment segment;
    transcribe_segment_init(&segment);
    if (!get_segment(live, index, &segment)) {
        return nullptr;
    }
    return segment.text == nullptr ? nullptr : env->NewStringUTF(segment.text);
}

JNIEXPORT jlongArray JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeSegmentBounds(JNIEnv *env, jobject, jlong sessionPtr,
                                                              jint fromIndex) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    const jint count = segment_count(live);
    if (fromIndex < 0 || count <= fromIndex) {
        return env->NewLongArray(0);
    }
    std::vector<jlong> bounds;
    bounds.reserve(static_cast<size_t>(count - fromIndex) * 2);
    for (jint i = fromIndex; i < count; ++i) {
        transcribe_segment segment;
        transcribe_segment_init(&segment);
        if (!get_segment(live, i, &segment)) {
            bounds.push_back(0);
            bounds.push_back(0);
            continue;
        }
        bounds.push_back(static_cast<jlong>(segment.t0_ms));
        bounds.push_back(static_cast<jlong>(segment.t1_ms));
    }
    jlongArray out = env->NewLongArray(static_cast<jsize>(bounds.size()));
    env->SetLongArrayRegion(out, 0, static_cast<jsize>(bounds.size()), bounds.data());
    return out;
}

JNIEXPORT jintArray JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeSegmentWordRanges(JNIEnv *env, jobject,
                                                              jlong sessionPtr,
                                                              jint fromIndex) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    const jint count = segment_count(live);
    if (fromIndex < 0 || count <= fromIndex) {
        return env->NewIntArray(0);
    }
    std::vector<jint> ranges;
    ranges.reserve(static_cast<size_t>(count - fromIndex) * 2);
    for (jint i = fromIndex; i < count; ++i) {
        transcribe_segment segment;
        transcribe_segment_init(&segment);
        if (!get_segment(live, i, &segment)) {
            ranges.push_back(0);
            ranges.push_back(0);
            continue;
        }
        ranges.push_back(segment.first_word);
        ranges.push_back(segment.n_words);
    }
    jintArray out = env->NewIntArray(static_cast<jsize>(ranges.size()));
    env->SetIntArrayRegion(out, 0, static_cast<jsize>(ranges.size()), ranges.data());
    return out;
}

JNIEXPORT jlongArray JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeWordBounds(JNIEnv *env, jobject, jlong sessionPtr,
                                                              jint fromIndex) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    const jint count = word_count(live);
    if (fromIndex < 0 || count <= fromIndex) {
        return env->NewLongArray(0);
    }
    std::vector<jlong> bounds;
    bounds.reserve(static_cast<size_t>(count - fromIndex) * 2);
    for (jint i = fromIndex; i < count; ++i) {
        transcribe_word word;
        transcribe_word_init(&word);
        if (!get_word(env, live, i, &word)) {
            if (env->ExceptionCheck()) return nullptr;
            bounds.push_back(0);
            bounds.push_back(0);
            continue;
        }
        bounds.push_back(static_cast<jlong>(word.t0_ms));
        bounds.push_back(static_cast<jlong>(word.t1_ms));
    }
    jlongArray out = env->NewLongArray(static_cast<jsize>(bounds.size()));
    env->SetLongArrayRegion(out, 0, static_cast<jsize>(bounds.size()), bounds.data());
    return out;
}

JNIEXPORT jstring JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeWordText(JNIEnv *env, jobject, jlong sessionPtr,
                                                              jint index) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    if (live == nullptr) {
        return nullptr;
    }
    transcribe_word word;
    transcribe_word_init(&word);
    if (!get_word(env, live, index, &word)) {
        return nullptr;
    }
    return word.text == nullptr ? nullptr : env->NewStringUTF(word.text);
}

JNIEXPORT jboolean JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeWasAborted(JNIEnv *, jobject, jlong sessionPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    return live != nullptr && (live->audio_session != nullptr ? live->audio_aborted
                              : transcribe_was_aborted(live->session)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeResetTimings(JNIEnv *, jobject, jlong sessionPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    // audio.cpp keeps no cumulative timing counters in its C ABI; its stream
    // timing state starts afresh at each begin. Do not reset an active decode.
    if (live != nullptr && live->audio_session == nullptr) {
        transcribe_reset_timings(live->session);
    }
}

JNIEXPORT jlong JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeAbortNew(JNIEnv *, jclass) {
    return reinterpret_cast<jlong>(new (std::nothrow) abort_flag());
}

JNIEXPORT void JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeAbortSet(JNIEnv *, jobject, jlong flagPtr) {
    auto *flag = reinterpret_cast<abort_flag *>(flagPtr);
    if (flag != nullptr) {
        flag->cancelled.store(true);
    }
}

JNIEXPORT void JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeAbortFree(JNIEnv *, jobject, jlong flagPtr) {
    delete reinterpret_cast<abort_flag *>(flagPtr);
}

JNIEXPORT jint JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeStreamBegin(JNIEnv *env, jobject, jlong sessionPtr,
                                                            jlong modelPtr, jstring language, jstring prompt,
                                                            jint task, jlong flagPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    auto *held = reinterpret_cast<loaded_model *>(modelPtr);
    if (live == nullptr) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), "no session");
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (live->audio_session != nullptr) {
        return audio_begin(env, live, to_std_or_empty(env, language), task,
                           reinterpret_cast<void *>(flagPtr));
    }
    transcribe_set_abort_callback(live->session, abort_reached, reinterpret_cast<void *>(flagPtr));
    transcribe_run_params run;
    const auto lang = to_std_or_empty(env, language);
    const auto context = to_std_or_empty(env, prompt);
    fill_run_params(held, &run, lang, context, task);
    transcribe_stream_params stream;
    transcribe_stream_params_init(&stream);
    return static_cast<jint>(transcribe_stream_begin(live->session, &run, &stream));
}

JNIEXPORT jint JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeStreamFeed(JNIEnv *env, jobject, jlong sessionPtr,
                                                          jobject buffer, jint sampleCount) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    if (live == nullptr) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "no session");
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (live->audio_session != nullptr && audio_cancelled(env, live)) return TRANSCRIBE_ERR_ABORTED;
    const float *pcm = nullptr;
    if (!read_pcm(env, buffer, sampleCount, &pcm)) {
        if (live->audio_session != nullptr) {
            audio_clear_results(live);
            audiocpp_stream_reset(live->audio_session);
        }
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (live->audio_session != nullptr) return audio_feed(env, live, pcm, sampleCount);
    return static_cast<jint>(transcribe_stream_feed(live->session, pcm, sampleCount, nullptr));
}

JNIEXPORT jint JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeStreamFinalize(JNIEnv *env, jobject, jlong sessionPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    if (live != nullptr && live->audio_session != nullptr) return audio_finish(env, live);
    return live == nullptr ? TRANSCRIBE_ERR_INVALID_ARG
                           : static_cast<jint>(transcribe_stream_finalize(live->session, nullptr));
}

JNIEXPORT void JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeStreamReset(JNIEnv *env, jobject, jlong sessionPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    if (live != nullptr && live->audio_session != nullptr) {
        audio_reset(env, live);
        return;
    }
    if (live != nullptr) {
        transcribe_stream_reset(live->session);
    }
}

JNIEXPORT jint JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeStreamRevision(JNIEnv *, jobject, jlong sessionPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    return live == nullptr ? 0 : live->audio_session != nullptr ? live->audio_revision
                                                               : transcribe_stream_revision(live->session);
}

JNIEXPORT jstring JNICALL
Java_org_scrib_transcriber_TranscribeLib_00024Companion_nativeStreamCommittedText(JNIEnv *env, jobject, jlong sessionPtr) {
    auto *live = reinterpret_cast<live_session *>(sessionPtr);
    if (live == nullptr) {
        return nullptr;
    }
    if (live->audio_session != nullptr) return from_std(env, live->audio_text);
    transcribe_stream_text text;
    transcribe_stream_text_init(&text);
    if (transcribe_stream_get_text(live->session, &text) != TRANSCRIBE_OK) {
        return nullptr;
    }
    if (text.committed_text == nullptr || text.committed_text_bytes == 0) {
        return nullptr;
    }
    return env->NewStringUTF(text.committed_text);
}

}
