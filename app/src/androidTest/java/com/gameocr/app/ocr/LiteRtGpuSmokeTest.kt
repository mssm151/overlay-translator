package com.gameocr.app.ocr

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.gameocr.app.data.OcrEngineKind
import com.gameocr.app.data.PaddleModelVersion
import com.gameocr.app.data.PaddleOcrAccelerator
import dagger.hilt.android.EntryPointAccessors
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * 真机 GPU 冒烟测试。模型需先由 App 下载或测试脚本放进 files/models/paddle/v6small。
 * 只验证 LiteRT GPU 会话能创建并输出合法张量；不依赖模型下载流程。
 */
@RunWith(AndroidJUnit4::class)
class LiteRtGpuSmokeTest {

    @Test
    fun gpuDetectionAndRecognitionProduceValidTensors() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val dir = File(context.filesDir, "models/paddle/v6small")
        assumeTrue("LiteRT models are not installed", dir.isDirectory && dir.listFiles()?.isNotEmpty() == true)
        val files = PaddleModelInstaller.LiteRtFiles(
            det = File(dir, "litert_det.tflite"),
            rec = mapOf(
                320 to File(dir, "litert_rec_320.tflite"),
                640 to File(dir, "litert_rec_640.tflite"),
                960 to File(dir, "litert_rec_960.tflite"),
            ),
            charset = File(dir, "litert_characters.json"),
        )
        assumeTrue("LiteRT models are incomplete", files.allReady)

        val engine = LiteRtPaddleEngine(files)
        val page = Bitmap.createBitmap(1080, 1920, Bitmap.Config.ARGB_8888)
        val line = Bitmap.createBitmap(640, 96, Bitmap.Config.ARGB_8888)
        try {
            page.eraseColor(Color.WHITE)
            line.eraseColor(Color.WHITE)
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.BLACK
                textSize = 72f
            }
            Canvas(page).drawText("こんにちは世界", 80f, 500f, paint)
            Canvas(line).drawText("こんにちは世界", 12f, 72f, paint)

            val detection = engine.detect(page)
            assertEquals(640, detection.outputWidth)
            assertEquals(640, detection.outputHeight)
            assertTrue(detection.ratioX > 0f && detection.ratioY > 0f)
            val maxProbability = detection.probMap.maxOf { row -> row.max() }
            println("LiteRT GPU det maxProbability=$maxProbability elapsed=${detection.elapsedMs}ms")

            val recognition = engine.recognize(line)
            assertEquals(18710, recognition.numClasses)
            assertTrue(recognition.steps > 0)
            println(
                "LiteRT GPU rec bucket=${recognition.bucketWidth} steps=${recognition.steps} " +
                    "score=${recognition.score} text='${recognition.text}' " +
                    "elapsed=${recognition.elapsedMs}ms"
            )
        } finally {
            engine.close()
            page.recycle()
            line.recycle()
        }
    }

    /** 走 App 的 Hilt 单例与 Settings，验证 CPU/GPU 选择确实进入完整 OCR 管线。 */
    @Test
    fun appPaddlePipelineRunsWithSelectedAccelerator() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val entryPoint = EntryPointAccessors.fromApplication(
            context.applicationContext,
            OcrPipelineEntryPoint::class.java,
        )
        val settings = entryPoint.settingsRepository().get()
        assumeTrue(
            "GPU + PP-OCRv6 small is not selected",
            settings.paddleOcrAccelerator == PaddleOcrAccelerator.GPU &&
                settings.paddleModelVersion == PaddleModelVersion.V6_SMALL,
        )
        val page = Bitmap.createBitmap(1080, 1920, Bitmap.Config.ARGB_8888)
        try {
            page.eraseColor(Color.WHITE)
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.BLACK
                textSize = 96f
            }
            Canvas(page).drawText("こんにちは世界", 60f, 600f, paint)
            val engine = entryPoint.paddleOcrEngine()
            val started = android.os.SystemClock.elapsedRealtime()
            val blocks = engine.recognize(page, OcrEngineKind.PADDLE_ONNX, settings)
            val coldMs = android.os.SystemClock.elapsedRealtime() - started
            val warmStarted = android.os.SystemClock.elapsedRealtime()
            val warmBlocks = engine.recognize(page, OcrEngineKind.PADDLE_ONNX, settings)
            val warmMs = android.os.SystemClock.elapsedRealtime() - warmStarted
            println(
                "Paddle pipeline accelerator=${settings.paddleOcrAccelerator} " +
                    "version=${settings.paddleModelVersion} cold=${coldMs}ms warm=${warmMs}ms " +
                    "blocks=${blocks.size}/${warmBlocks.size} " +
                    "text='${warmBlocks.joinToString(" | ") { it.text }}'"
            )
            assertTrue("Expected at least one recognized block", blocks.isNotEmpty())
            assertTrue("Expected the warm run to recognize text", warmBlocks.isNotEmpty())
        } finally {
            page.recycle()
        }
    }

    /** manga-ocr 目前是 ONNX CPU；先量化冷/热耗时，判断还值不值得上别的后端。 */
    @Test
    fun mangaOcrColdAndWarmTiming() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val entryPoint = EntryPointAccessors.fromApplication(
            context.applicationContext,
            OcrPipelineEntryPoint::class.java,
        )
        val settings = entryPoint.settingsRepository().get().copy(ocrEngine = OcrEngineKind.MANGA_OCR_JA)
        val page = Bitmap.createBitmap(1080, 1920, Bitmap.Config.ARGB_8888)
        try {
            page.eraseColor(Color.WHITE)
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.BLACK
                textSize = 96f
            }
            Canvas(page).drawText("こんにちは世界", 60f, 600f, paint)
            val engine = entryPoint.mangaOcrEngine()
            val coldStarted = android.os.SystemClock.elapsedRealtime()
            val cold = engine.recognize(page, OcrEngineKind.MANGA_OCR_JA, settings)
            val coldMs = android.os.SystemClock.elapsedRealtime() - coldStarted
            val warmStarted = android.os.SystemClock.elapsedRealtime()
            val warm = engine.recognize(page, OcrEngineKind.MANGA_OCR_JA, settings)
            val warmMs = android.os.SystemClock.elapsedRealtime() - warmStarted
            println(
                "MangaOcr pipeline cold=${coldMs}ms warm=${warmMs}ms " +
                    "blocks=${cold.size}/${warm.size} text='${warm.joinToString(" | ") { it.text }}'"
            )
        } finally {
            page.recycle()
        }
    }
}
