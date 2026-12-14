package com.gameocr.app.ocr

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.gameocr.app.data.OcrEngineKind
import com.gameocr.app.data.PaddleModelVersion
import com.gameocr.app.data.PaddleOcrAccelerator
import com.gameocr.app.data.Settings
import com.google.ai.edge.litert.CompiledModel
import dagger.hilt.android.EntryPointAccessors
import kotlinx.coroutines.runBlocking
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * 真机 A/B：同一张页面分别用 PP-OCRv6 small 的 ONNX CPU 与 LiteRT GPU 跑完整 OCR，
 * 打印冷/热耗时，用来回答“GPU 在实际页面到底有没有加速”。
 *
 * 页面来源（优先真实漫画页，避免提交版权素材）：
 *   adb push det_page.png /sdcard/Android/data/com.gameocr.app.debug/files/manga_ab.png
 * 没有该文件时退化为合成的竖排日文页面，只用于计时。
 *
 * 只打印，不做断言：GPU 受温度和 delegate 编译影响，偶尔会比 CPU 慢。
 */
@RunWith(AndroidJUnit4::class)
class PaddleAcceleratorAbTest {

    private data class Run(
        val label: String,
        val timesMs: List<Long>,
        val blocks: Int,
        val text: String,
    ) {
        val medianMs: Long get() = timesMs.sorted()[timesMs.size / 2]
        override fun toString(): String =
            "$label cold=${timesMs.first()}ms median=${medianMs}ms " +
                "all=${timesMs.joinToString(",")} blocks=$blocks text='$text'"
    }

    @Test
    fun cpuVsGpuOnTheSamePage() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val entryPoint = EntryPointAccessors.fromApplication(
            context.applicationContext,
            OcrPipelineEntryPoint::class.java,
        )
        val dir = File(context.filesDir, "models/paddle/v6small")
        assumeTrue(
            "PP-OCRv6 small ONNX files are not installed",
            File(dir, "det.onnx").isFile && File(dir, "rec.onnx").isFile &&
                File(dir, "keys.yml").isFile,
        )
        val gpuReady = File(dir, "litert_det.tflite").isFile &&
            File(dir, "litert_rec_320.tflite").isFile &&
            File(dir, "litert_rec_640.tflite").isFile &&
            File(dir, "litert_characters.json").isFile

        val engine = entryPoint.paddleOcrEngine()
        val base = entryPoint.settingsRepository().get()
        val page = loadPage(context)
        try {
            val cpu = measure(
                engine,
                page,
                base.copy(
                    paddleModelVersion = PaddleModelVersion.V6_SMALL,
                    paddleOcrAccelerator = PaddleOcrAccelerator.CPU,
                ),
            )
            println("PaddleAB $cpu")
            if (gpuReady) {
                val gpu = measure(
                    engine,
                    page,
                    base.copy(
                        paddleModelVersion = PaddleModelVersion.V6_SMALL,
                        paddleOcrAccelerator = PaddleOcrAccelerator.GPU,
                    ),
                )
                println("PaddleAB $gpu")
                println(
                    "PaddleAB summary det+rec CPU median=${cpu.medianMs}ms " +
                        "GPU median=${gpu.medianMs}ms ratio=" +
                        "%.2f".format(cpu.medianMs.toDouble() / gpu.medianMs.coerceAtLeast(1)),
                )
            } else {
                println("PaddleAB GPU LiteRT files missing; skipped")
            }

            val mangaDir = File(context.filesDir, "models/paddle/v6manga")
            if (File(mangaDir, "det.onnx").isFile && File(mangaDir, "rec.onnx").isFile &&
                File(mangaDir, "keys.txt").isFile
            ) {
                val manga = measure(
                    engine,
                    page,
                    base.copy(
                        paddleModelVersion = PaddleModelVersion.V6_MANGA,
                        paddleOcrAccelerator = PaddleOcrAccelerator.CPU,
                    ),
                )
                println("PaddleAB $manga")
                val mangaGpuReady = File(mangaDir, "litert_det.tflite").isFile &&
                    File(mangaDir, "litert_rec_320.tflite").isFile &&
                    File(mangaDir, "litert_rec_640.tflite").isFile &&
                    File(mangaDir, "litert_rec_992.tflite").isFile &&
                    File(mangaDir, "litert_characters.json").isFile
                if (mangaGpuReady) {
                    val mangaGpu = measure(
                        engine,
                        page,
                        base.copy(
                            paddleModelVersion = PaddleModelVersion.V6_MANGA,
                            paddleOcrAccelerator = PaddleOcrAccelerator.GPU,
                        ),
                    )
                    println("PaddleAB $mangaGpu")
                    println(
                        "PaddleAB summary V6_MANGA CPU median=${manga.medianMs}ms " +
                            "GPU median=${mangaGpu.medianMs}ms ratio=" +
                            "%.2f".format(manga.medianMs.toDouble() / mangaGpu.medianMs.coerceAtLeast(1)),
                    )
                } else {
                    println("PaddleAB V6_MANGA LiteRT files missing; skipped")
                }
            } else {
                println("PaddleAB V6_MANGA models not installed; skipped")
            }
        } finally {
            page.recycle()
        }
    }

    @Test
    fun benchmarkGpuBackends() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val dir = File(context.filesDir, "models/paddle/v6small")
        val files = PaddleModelInstaller.LiteRtFiles(
            det = File(dir, "litert_det.tflite"),
            rec = mapOf(
                320 to File(dir, "litert_rec_320.tflite"),
                640 to File(dir, "litert_rec_640.tflite"),
                960 to File(dir, "litert_rec_960.tflite"),
            ),
            charset = File(dir, "litert_characters.json"),
        )
        assumeTrue("LiteRT files missing", files.allReady)
        val page = loadPage(context)
        val line = Bitmap.createBitmap(200, 48, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.WHITE)
            val canvas = Canvas(this)
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.BLACK
                textSize = 36f
            }
            canvas.drawText("こんにちは", 10f, 38f, paint)
        }
        try {
            val backends = listOf(
                CompiledModel.GpuOptions.Backend.OPENCL,
                CompiledModel.GpuOptions.Backend.WEBGPU,
                CompiledModel.GpuOptions.Backend.OPENGL,
            )
            for (backend in backends) {
                val cacheDir = File(context.cacheDir, "litert_backend_bench_${backend.name}")
                try {
                    LiteRtPaddleEngine(files, cacheDir = cacheDir, backend = backend).use { engine ->
                        val detCold = engine.detect(page).elapsedMs
                        val detWarm = List(5) { engine.detect(page).elapsedMs }.sorted()
                        val recColdRes = engine.recognize(line)
                        val recWarm = List(5) { engine.recognize(line).elapsedMs }.sorted()
                        println(
                            "PaddleBackend backend=${backend.name} " +
                                "detCold=${detCold}ms detMedian=${detWarm[2]}ms detAll=${detWarm.joinToString(",")} " +
                                "recCold=${recColdRes.elapsedMs}ms recMedian=${recWarm[2]}ms recAll=${recWarm.joinToString(",")} " +
                                "recText='${recColdRes.text}' score=%.3f".format(recColdRes.score),
                        )
                    }
                } catch (t: Throwable) {
                    println("PaddleBackend backend=${backend.name} FAILED: ${t.javaClass.simpleName}: ${t.message}")
                }
            }
        } finally {
            page.recycle()
            line.recycle()
        }
    }

    private suspend fun measure(
        engine: PaddleOcrEngine,
        page: Bitmap,
        settings: Settings,
        runs: Int = 3,
    ): Run {
        val times = mutableListOf<Long>()
        var lastText = ""
        var lastBlocks = 0
        repeat(runs) {
            val started = SystemClock.elapsedRealtime()
            val blocks = engine.recognize(page, OcrEngineKind.PADDLE_ONNX, settings)
            times += SystemClock.elapsedRealtime() - started
            lastBlocks = blocks.size
            lastText = blocks.joinToString(" | ") { it.text }.take(120)
        }
        return Run("accelerator=${settings.paddleOcrAccelerator} version=${settings.paddleModelVersion}", times, lastBlocks, lastText)
    }

    private fun loadPage(context: android.content.Context): Bitmap {
        val external = File(context.getExternalFilesDir(null), "manga_ab.png")
        if (external.isFile) {
            BitmapFactory.decodeFile(external.absolutePath)?.let {
                println("PaddleAB page=${external.absolutePath} ${it.width}x${it.height}")
                return it
            }
        }
        println("PaddleAB page=synthetic")
        val bitmap = Bitmap.createBitmap(1080, 1920, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.WHITE)
        val canvas = Canvas(bitmap)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.BLACK
            textSize = 56f
        }
        // 竖排：旋转画布后逐列绘制，模拟日漫气泡里的纵向书写。
        for (column in 0 until 4) {
            val x = 120f + column * 240f
            val chars = "こんにちは世界ありがとう"
            chars.forEachIndexed { index, ch ->
                canvas.drawText(ch.toString(), x, 180f + index * 64f, paint)
            }
        }
        return bitmap
    }
}
