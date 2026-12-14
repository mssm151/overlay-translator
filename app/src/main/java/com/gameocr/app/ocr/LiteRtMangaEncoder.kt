package com.gameocr.app.ocr

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Paint
import android.os.SystemClock
import com.gameocr.app.util.InferenceTiming
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import com.google.ai.edge.litert.TensorType
import java.io.File
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.Future

internal class PreparedLiteRtMangaEncoderInput(
    val nhwc: FloatArray,
    val batchSize: Int,
    val preprocessUs: Long,
    val scaleUs: Long,
    val grayUs: Long,
    val pixelReadUs: Long,
    val nhwcUs: Long,
)

internal class LiteRtMangaEncoderOutput(
    val hidden: FloatArray,
    val batchSize: Int,
    val runUs: Long,
)

/**
 * LiteRT GPU ViT encoder for manga-ocr (`[B, 224, 224, 3]` NHWC -> `[B, 197, 192]` FP32).
 *
 * All LiteRT GPU compilation, inference, and cleanup execute on a single dedicated worker thread
 * so GPU resources maintain thread affinity and can overlap with CPU autoregressive decoding.
 */
internal class LiteRtMangaEncoder(
    private val b1File: File? = null,
    private val b4File: File? = null,
    private val cacheDir: File? = null,
    private val precision: CompiledModel.GpuOptions.Precision = CompiledModel.GpuOptions.Precision.FP32,
    private val backend: CompiledModel.GpuOptions.Backend = CompiledModel.GpuOptions.Backend.AUTOMATIC,
) : AutoCloseable {

    private val worker = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "manga-litert-gpu").apply { isDaemon = true }
    }
    private var sessionB1: Session? = null
    private var sessionB4: Session? = null
    @Volatile
    private var closed = false

    init {
        require(b1File != null || b4File != null) { "At least one LiteRT encoder file is required" }
    }

    fun prewarm() {
        check(!closed) { "LiteRtMangaEncoder is closed" }
        awaitFuture(
            worker.submit(
                Callable {
                    if (b4File != null) ensureSessionB4()
                    if (b1File != null) ensureSessionB1()
                },
            ),
        )
    }

    fun prepare(crops: List<Bitmap>): PreparedLiteRtMangaEncoderInput {
        require(crops.isNotEmpty()) { "Encoder batch cannot be empty" }
        val totalStartedAtNs = SystemClock.elapsedRealtimeNanos()
        val batchSize = crops.size
        val perImageFloats = IMG_SIZE * IMG_SIZE * 3
        val out = FloatArray(batchSize * perImageFloats)
        val pixels = IntArray(IMG_SIZE * IMG_SIZE)
        var scaleUs = 0L
        var grayUs = 0L
        var pixelReadUs = 0L
        var nhwcUs = 0L

        for (index in crops.indices) {
            val crop = crops[index]
            val tScale = SystemClock.elapsedRealtimeNanos()
            val squashed = if (crop.width == IMG_SIZE && crop.height == IMG_SIZE) {
                crop
            } else {
                Bitmap.createScaledBitmap(crop, IMG_SIZE, IMG_SIZE, true)
            }
            scaleUs += InferenceTiming.elapsedUs(tScale, SystemClock.elapsedRealtimeNanos())

            val tGray = SystemClock.elapsedRealtimeNanos()
            val grayRgb = toGrayThenRgb(squashed)
            if (squashed !== crop) squashed.recycle()
            grayUs += InferenceTiming.elapsedUs(tGray, SystemClock.elapsedRealtimeNanos())

            val tPixels = SystemClock.elapsedRealtimeNanos()
            grayRgb.getPixels(pixels, 0, IMG_SIZE, 0, 0, IMG_SIZE, IMG_SIZE)
            grayRgb.recycle()
            pixelReadUs += InferenceTiming.elapsedUs(tPixels, SystemClock.elapsedRealtimeNanos())

            val tNhwc = SystemClock.elapsedRealtimeNanos()
            var dst = index * perImageFloats
            for (i in 0 until IMG_SIZE * IMG_SIZE) {
                val p = pixels[i]
                val r = (((p shr 16) and 0xFF) / 255f - 0.5f) / 0.5f
                val g = (((p shr 8) and 0xFF) / 255f - 0.5f) / 0.5f
                val b = ((p and 0xFF) / 255f - 0.5f) / 0.5f
                out[dst++] = r
                out[dst++] = g
                out[dst++] = b
            }
            nhwcUs += InferenceTiming.elapsedUs(tNhwc, SystemClock.elapsedRealtimeNanos())
        }

        val preprocessUs = InferenceTiming.elapsedUs(totalStartedAtNs, SystemClock.elapsedRealtimeNanos())
        return PreparedLiteRtMangaEncoderInput(
            nhwc = out,
            batchSize = batchSize,
            preprocessUs = preprocessUs,
            scaleUs = scaleUs,
            grayUs = grayUs,
            pixelReadUs = pixelReadUs,
            nhwcUs = nhwcUs,
        )
    }

    fun submit(input: PreparedLiteRtMangaEncoderInput): Future<LiteRtMangaEncoderOutput> {
        check(!closed) { "LiteRtMangaEncoder is closed" }
        return worker.submit(Callable { runOnWorker(input) })
    }

    fun encode(crops: List<Bitmap>): LiteRtMangaEncoderOutput {
        val prepared = prepare(crops)
        return awaitFuture(submit(prepared))
    }

    private fun runOnWorker(input: PreparedLiteRtMangaEncoderInput): LiteRtMangaEncoderOutput {
        val startedAtNs = SystemClock.elapsedRealtimeNanos()
        val batchSize = input.batchSize
        val hidden: FloatArray = when {
            batchSize == 1 && b1File != null -> {
                ensureSessionB1().run(input.nhwc)
            }
            batchSize <= 4 && b4File != null && (b1File == null || batchSize >= 2) -> {
                val session = ensureSessionB4()
                val padded = if (batchSize == 4) {
                    input.nhwc
                } else {
                    FloatArray(4 * IMG_SIZE * IMG_SIZE * 3).also { dst ->
                        System.arraycopy(input.nhwc, 0, dst, 0, input.nhwc.size)
                    }
                }
                val raw = session.run(padded)
                if (batchSize == 4) raw else raw.copyOf(batchSize * HIDDEN_FLOATS_PER_ROW)
            }
            else -> {
                val session = ensureSessionB1()
                val perImage = IMG_SIZE * IMG_SIZE * 3
                val out = FloatArray(batchSize * HIDDEN_FLOATS_PER_ROW)
                val single = FloatArray(perImage)
                for (row in 0 until batchSize) {
                    System.arraycopy(input.nhwc, row * perImage, single, 0, perImage)
                    val rowHidden = session.run(single)
                    System.arraycopy(rowHidden, 0, out, row * HIDDEN_FLOATS_PER_ROW, HIDDEN_FLOATS_PER_ROW)
                }
                out
            }
        }
        val runUs = InferenceTiming.elapsedUs(startedAtNs, SystemClock.elapsedRealtimeNanos())
        return LiteRtMangaEncoderOutput(
            hidden = hidden,
            batchSize = batchSize,
            runUs = runUs,
        )
    }

    private fun ensureSessionB1(): Session {
        sessionB1?.let { return it }
        val file = requireNotNull(b1File) { "b1 LiteRT encoder file missing" }
        return Session(
            file = file,
            batchSize = 1,
            cacheDir = cacheDir,
            precision = precision,
            backend = backend,
        ).also { sessionB1 = it }
    }

    private fun ensureSessionB4(): Session {
        sessionB4?.let { return it }
        val file = requireNotNull(b4File) { "b4 LiteRT encoder file missing" }
        return Session(
            file = file,
            batchSize = 4,
            cacheDir = cacheDir,
            precision = precision,
            backend = backend,
        ).also { sessionB4 = it }
    }

    override fun close() {
        if (closed) return
        closed = true
        runCatching {
            awaitFuture(
                worker.submit(
                    Callable {
                        runCatching { sessionB1?.close() }
                        runCatching { sessionB4?.close() }
                        sessionB1 = null
                        sessionB4 = null
                    },
                ),
            )
        }
        worker.shutdown()
    }

    private class Session(
        file: File,
        batchSize: Int,
        cacheDir: File?,
        precision: CompiledModel.GpuOptions.Precision,
        backend: CompiledModel.GpuOptions.Backend,
    ) : AutoCloseable {
        private var model: CompiledModel? = null
        private var inputs: List<TensorBuffer> = emptyList()
        private var outputs: List<TensorBuffer> = emptyList()

        init {
            try {
                val serializationDir = cacheDir?.let { dir ->
                    if (dir.isDirectory || dir.mkdirs()) dir.absolutePath else null
                }
                val options = CompiledModel.Options(Accelerator.GPU).apply {
                    gpuOptions = CompiledModel.GpuOptions(
                        precision = precision,
                        backend = backend,
                        serializationDir = serializationDir,
                        modelCacheKey = serializationDir?.let {
                            "${file.name}_${file.length()}_${precision.name}_${backend.name}"
                        },
                        serializeProgramCache = serializationDir != null,
                    )
                }
                val compiled = CompiledModel.create(file.absolutePath, options)
                model = compiled
                val inputType = firstTensorType(listOf("pixel_values", "args_0", "x")) { name ->
                    compiled.getInputTensorType(name)
                }
                val outputType = firstTensorType(listOf("last_hidden_state", "output_0", "Identity")) { name ->
                    compiled.getOutputTensorType(name)
                }
                val expectedIn = listOf(batchSize, IMG_SIZE, IMG_SIZE, 3)
                val expectedOut = listOf(batchSize, SEQ_LEN, HIDDEN_DIM)
                require(
                    inputType.elementType == TensorType.ElementType.FLOAT &&
                        inputType.layout?.dimensions == expectedIn
                ) { "Unexpected LiteRT ViT input ${inputType.layout?.dimensions} expected $expectedIn" }
                require(
                    outputType.elementType == TensorType.ElementType.FLOAT &&
                        outputType.layout?.dimensions == expectedOut
                ) { "Unexpected LiteRT ViT output ${outputType.layout?.dimensions} expected $expectedOut" }
                inputs = compiled.createInputBuffers()
                outputs = compiled.createOutputBuffers()
                require(inputs.size == 1 && outputs.size == 1) {
                    "Expected single input and output buffer for LiteRT ViT encoder"
                }
            } catch (failure: Throwable) {
                close()
                throw failure
            }
        }

        fun run(input: FloatArray): FloatArray {
            inputs.single().writeFloat(input)
            checkNotNull(model).run(inputs, outputs)
            return outputs.single().readFloat()
        }

        private fun firstTensorType(
            names: List<String>,
            lookup: (String) -> TensorType,
        ): TensorType {
            var lastError: Throwable? = null
            for (name in names) {
                try {
                    return lookup(name)
                } catch (error: Throwable) {
                    lastError = error
                }
            }
            throw checkNotNull(lastError) { "No LiteRT tensor matched $names" }
        }

        override fun close() {
            try {
                try {
                    inputs.forEach { it.close() }
                } finally {
                    outputs.forEach { it.close() }
                }
            } finally {
                model?.close()
                model = null
                inputs = emptyList()
                outputs = emptyList()
            }
        }
    }

    companion object {
        const val IMG_SIZE = 224
        const val SEQ_LEN = 197
        const val HIDDEN_DIM = 192
        const val HIDDEN_FLOATS_PER_ROW = SEQ_LEN * HIDDEN_DIM

        private val GRAY_COLOR_FILTER = ColorMatrixColorFilter(
            ColorMatrix(
                floatArrayOf(
                    0.299f, 0.587f, 0.114f, 0f, 0f,
                    0.299f, 0.587f, 0.114f, 0f, 0f,
                    0.299f, 0.587f, 0.114f, 0f, 0f,
                    0f, 0f, 0f, 1f, 0f,
                ),
            ),
        )

        private fun toGrayThenRgb(src: Bitmap): Bitmap {
            val out = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(out)
            val paint = Paint().apply {
                isAntiAlias = false
                isFilterBitmap = true
                colorFilter = GRAY_COLOR_FILTER
            }
            canvas.drawBitmap(src, 0f, 0f, paint)
            return out
        }

        internal fun <T> awaitFuture(future: Future<T>): T {
            var interrupted = false
            try {
                while (true) {
                    try {
                        return future.get()
                    } catch (_: InterruptedException) {
                        interrupted = true
                    } catch (failure: ExecutionException) {
                        throw failure.cause ?: failure
                    }
                }
            } finally {
                if (interrupted) Thread.currentThread().interrupt()
            }
        }
    }
}
