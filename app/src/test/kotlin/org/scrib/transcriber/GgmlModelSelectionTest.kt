package org.scrib.transcriber

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class GgmlModelSelectionTest {

    private val v4 = "gigaam-v4-rnnt-q8_0.gguf"
    private val v3 = "gigaam-v3-ctc-Q4_K_M.gguf"

    private fun info(languages: List<String>, languageDetect: Boolean = false) = TranscribeModelInfo(
        arch = "gigaam", variant = "rnnt", languages = languages,
        streaming = true, translate = false, languageDetect = languageDetect,
        contextPrompt = false, longForm = true, maxAudioMs = 0L
    )

    @Test
    fun selectedGigaamExposesLanguagesBeforeLoading() {
        val bilingual = selectedModelCapabilities(v4, "/models/$v4", null, null)
        assertArrayEquals(arrayOf("ru", "en"), bilingual.supportedLanguages)
        assertFalse(bilingual.autoDetectLanguage)

        val russian = selectedModelCapabilities(v3, "/models/$v3", null, null)
        assertArrayEquals(arrayOf("ru"), russian.supportedLanguages)
    }

    @Test
    fun switchingFromLoadedV3ToV4DoesNotReuseRussianOnlyCapabilities() {
        val capabilities = selectedModelCapabilities(
            v4, "/models/$v4", "/models/$v3", info(listOf("ru"))
        )
        assertArrayEquals(arrayOf("ru", "en"), capabilities.supportedLanguages)
    }

    @Test
    fun switchingFromLoadedV4ToV3DoesNotAdvertiseEnglish() {
        val capabilities = selectedModelCapabilities(
            v3, "/models/$v3", "/models/$v4", info(listOf("ru", "en"), languageDetect = true)
        )
        assertArrayEquals(arrayOf("ru"), capabilities.supportedLanguages)
        assertFalse(capabilities.autoDetectLanguage)
    }

    @Test
    fun renamedLoadedModelUsesNativeMetadata() {
        val capabilities = selectedModelCapabilities(
            "custom.gguf", "/models/custom.gguf", "/models/custom.gguf", info(listOf("ru", "en"))
        )
        assertArrayEquals(arrayOf("ru", "en"), capabilities.supportedLanguages)
    }

    @Test
    fun nativeMetadataOverridesMisleadingFilename() {
        val capabilities = selectedModelCapabilities(
            v4, "/models/$v4", "/models/$v4", info(listOf("en"), languageDetect = true)
        )
        assertArrayEquals(arrayOf("en"), capabilities.supportedLanguages)
        assertTrue(capabilities.autoDetectLanguage)
    }

    @Test
    fun emptyNativeLanguagesRemainAuthoritative() {
        val capabilities = selectedModelCapabilities(
            v4, "/models/$v4", "/models/$v4", info(emptyList())
        )
        assertNull(capabilities.supportedLanguages)
    }

    @Test
    fun switchingToUnknownModelDropsLoadedLanguagesAndDetectionFlag() {
        val capabilities = selectedModelCapabilities(
            "renamed.gguf", "/models/renamed.gguf", "/models/$v4", info(listOf("ru", "en"))
        )
        assertNull(capabilities.supportedLanguages)
        assertTrue(capabilities.autoDetectLanguage)
    }

    @Test
    fun clearingSelectionDoesNotExposeLoadedCapabilities() {
        val capabilities = selectedModelCapabilities(null, null, "/models/$v4", info(listOf("ru", "en")))
        assertNull(capabilities.supportedLanguages)
        assertTrue(capabilities.autoDetectLanguage)
    }

    @Test
    fun sharedModelSelectionUsesItsOwnKey() {
        val capabilities = selectedModelCapabilities(
            "external:$v4", "external:$v4", "/models/$v3", info(listOf("ru"))
        )
        assertArrayEquals(arrayOf("ru", "en"), capabilities.supportedLanguages)
    }
}
