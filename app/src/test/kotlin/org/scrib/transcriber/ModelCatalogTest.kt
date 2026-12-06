package org.scrib.transcriber

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelCatalogTest {

    @Test
    fun importedGigaamV4IsRussianAndEnglish() {
        val fileName = "gigaam-v4-rnnt-q8_0.gguf"
        val url = "https://huggingface.co/amx-community/GigaAM-v4-GGUF/resolve/main/$fileName"
        val model = ModelCatalog.customModel(fileName, url)

        assertEquals(fileName, model.fileName)
        assertEquals(url, model.url)
        assertTrue(model.custom)
        assertTrue(model.multilingual)
        assertFalse(ModelCatalog.isEnglishOnly(fileName))
        assertEquals(listOf("ru", "en"), ModelCatalog.gigaamLanguages(fileName))
    }

    @Test
    fun gigaamV3RemainsRussianOnlyForCatalogAndImports() {
        val fileName = "gigaam-v3-ctc-Q4_K_M.gguf"
        val catalogModel = requireNotNull(ModelCatalog.byFileName(fileName))
        val importedModel = ModelCatalog.customModel(fileName, "")

        assertFalse(catalogModel.multilingual)
        assertFalse(importedModel.multilingual)
        assertFalse(ModelCatalog.isEnglishOnly(fileName))
        assertEquals(listOf("ru"), ModelCatalog.gigaamLanguages(fileName))
    }

    @Test
    fun gigaamHintsHandleUppercaseAndSharedModelNames() {
        assertEquals(
            listOf("ru", "en"),
            ModelCatalog.gigaamLanguages("external:GIGAAM-V4-RNNT-Q8_0.GGUF")
        )
        assertEquals(listOf("ru"), ModelCatalog.gigaamLanguages("gigaam_v3_ctc.gguf"))
    }

    @Test
    fun unrecognisedGigaamVersionsDoNotInheritKnownLanguages() {
        assertNull(ModelCatalog.gigaamLanguages("gigaam-v40-rnnt.gguf"))
        assertNull(ModelCatalog.gigaamLanguages("gigaam-v5-rnnt.gguf"))
        assertFalse(ModelCatalog.isEnglishOnly("gigaam-v5-rnnt.gguf"))
    }

    @Test
    fun englishOnlyImportsKeepTheirLanguageClassification() {
        for (fileName in listOf("ggml-base.en-q8_0.bin", "moonshine-tiny-Q8_0.gguf", "parakeet-tdt_ctc-110m-Q4_K_M.gguf")) {
            assertTrue(ModelCatalog.isEnglishOnly(fileName))
            assertFalse(ModelCatalog.customModel(fileName, "").multilingual)
        }
        assertTrue(ModelCatalog.customModel("ggml-small-q8_0.bin", "").multilingual)
    }
}
