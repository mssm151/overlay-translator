package com.gameocr.app.ocr

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.gameocr.app.data.OcrEngineKind
import com.gameocr.app.data.OverlayStyleMode
import com.gameocr.app.data.PaddleModelVersion
import com.gameocr.app.data.PaddleOcrAccelerator
import com.gameocr.app.data.RenderMode
import dagger.hilt.android.EntryPointAccessors
import kotlinx.coroutines.runBlocking
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class MangaOcrPerfAbTest {

    @Test
    fun profileMangaOcrOnRealPage() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val entryPoint = EntryPointAccessors.fromApplication(
            context.applicationContext,
            OcrPipelineEntryPoint::class.java,
        )
        val external = File(context.getExternalFilesDir(null), "manga_ab.png")
        assumeTrue("manga_ab.png missing", external.isFile)
        val page = checkNotNull(BitmapFactory.decodeFile(external.absolutePath))
        val engine = entryPoint.mangaOcrEngine()
        val base = entryPoint.settingsRepository().get()

        try {
            val configs = listOf(
                Triple("V6_SMALL_CPU", PaddleModelVersion.V6_SMALL, PaddleOcrAccelerator.CPU),
                Triple("V6_SMALL_GPU", PaddleModelVersion.V6_SMALL, PaddleOcrAccelerator.GPU),
                Triple("V6_MANGA_GPU", PaddleModelVersion.V6_MANGA, PaddleOcrAccelerator.GPU),
            )
            for ((label, detVer, accel) in configs) {
                val settings = base.copy(
                    ocrEngine = OcrEngineKind.MANGA_OCR_JA,
                    paddleModelVersion = detVer,
                    paddleOcrAccelerator = accel,
                    overlayStyleMode = OverlayStyleMode.ADAPTIVE,
                    renderMode = RenderMode.BLOCKS,
                )
                val times = mutableListOf<Long>()
                var lastText = ""
                var lastBlocks = 0
                repeat(3) {
                    val t0 = SystemClock.elapsedRealtime()
                    val blocks = engine.recognize(page, OcrEngineKind.MANGA_OCR_JA, settings)
                    times += SystemClock.elapsedRealtime() - t0
                    lastBlocks = blocks.size
                    lastText = blocks.joinToString(" | ") { it.text }.take(160)
                }
                val median = times.sorted()[1]
                println("MangaAB $label cold=${times[0]}ms median=${median}ms all=${times.joinToString(",")} blocks=$lastBlocks text='$lastText'")
            }
        } finally {
            page.recycle()
        }
    }
}
