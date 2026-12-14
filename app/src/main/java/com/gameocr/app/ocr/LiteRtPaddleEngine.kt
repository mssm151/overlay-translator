package com.gameocr.app.ocr

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.SystemClock
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import com.google.ai.edge.litert.TensorType
import java.io.File
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.Future
import kotlin.math.ceil
import kotlin.math.min
import kotlin.math.roundToInt
import org.json.JSONArray
import timber.log.Timber

/** GPU 检测的输入几何：内容在 640×640 输入中的位置与缩放。 */
internal data class LiteRtDetectionResult(
    val probMap: Array<FloatArray>,
    val inputWidth: Int,
    val inputHeight: Int,
    val outputWidth: Int,
    val outputHeight: Int,
    val contentWidth: Int,
    val contentHeight: Int,
    val padX: Float,
    val padY: Float,
    val ratioX: Float,
    val ratioY: Float,
    val elapsedMs: Long,
)

internal data class LiteRtRecognitionResult(
    val text: String,
    val score: Float,
    val steps: Int,
    val numClasses: Int,
    val nonBlankSteps: Int,
    val emittedChars: Int,
    val bucketWidth: Int,
    val contentWidth: Int,
    val requiredWidth: Int,
    val widthCapped: Boolean,
    val elapsedMs: Long,
)

internal data class LiteRtRecognitionSize(
    val bucketWidth: Int,
    val contentWidth: Int,
)

internal class PreparedLiteRtDetectionInput(
    val tensor: FloatArray,
    val contentWidth: Int,
    val contentHeight: Int,
    val padX: Float,
    val padY: Float,
    val ratioX: Float,
    val ratioY: Float,
)

internal class PreparedLiteRtRecognitionInput(
    val tensor: FloatArray,
    val size: LiteRtRecognitionSize,
    val requiredWidth: Int,
)

internal class LiteRtRawRecognition(
    val probabilities: FloatArray,
    val classes: List<String>,
)

/**
 * PP-OCRv6 small 识别模型是固定 shape 的：高固定 48，宽分 320/640/960 三档。
 * 行宽超过 960 时整行压缩到 960（与参考实现一致）。
 */
internal object LiteRtOcrSizing {
    const val TARGET_HEIGHT = 48
    const val DET_INPUT_SIDE = 640
    val REC_BUCKETS = listOf(320, 640, 960)
    val MANGA_REC_BUCKETS = listOf(320, 640, 992)

    fun recognitionSize(
        width: Int,
        height: Int,
        buckets: List<Int> = REC_BUCKETS,
    ): LiteRtRecognitionSize {
        require(width > 0) { "width must be positive" }
        require(height > 0) { "height must be positive" }
        require(buckets.isNotEmpty()) { "buckets must not be empty" }
        val required = ceil(TARGET_HEIGHT * width / height.toDouble()).toInt().coerceAtLeast(1)
        val bucket = buckets.firstOrNull { required <= it } ?: buckets.last()
        return LiteRtRecognitionSize(
            bucketWidth = bucket,
            contentWidth = required.coerceAtMost(bucket),
        )
    }
}

/**
 * LiteRT GPU 版 PP-OCRv6 small det/rec。
 *
 * LiteRT 的 GPU 资源有线程亲和性：CompiledModel 的创建、推理和释放必须发生在同一个专用线程，
 * 因此所有模型操作都投递到 [worker] 串行执行。调用方（[PaddleOcrEngine]）在失败时负责回退
 * ONNX CPU 路径，本类不做静默降级。
 */
internal class LiteRtPaddleEngine(
    private val files: PaddleModelInstaller.LiteRtFiles,
    private val cacheDir: File? = null,
    private val backend: CompiledModel.GpuOptions.Backend = CompiledModel.GpuOptions.Backend.AUTOMATIC,
    internal val detInputSide: Int = LiteRtOcrSizing.DET_INPUT_SIDE,
    private val recInputNhwc: Boolean = false,
) : AutoCloseable {

    private val worker = LiteRtModelThread()
    private val recBuckets: List<Int> = files.rec.keys.sorted().ifEmpty { LiteRtOcrSizing.REC_BUCKETS }
    private var detSession: LiteRtSession? = null
    private val recSessions = LinkedHashMap<Int, LiteRtSession>()
    private var charset: List<String>? = null
    private var closed = false

    fun prepareDetectionInput(bitmap: Bitmap): PreparedLiteRtDetectionInput {
        check(!closed) { "LiteRT OCR engine is closed" }
        return preprocessDetection(bitmap)
    }

    fun submitDetection(input: PreparedLiteRtDetectionInput): Future<FloatArray> {
        check(!closed) { "LiteRT OCR engine is closed" }
        return worker.submit { detectionSession().run(input.tensor) }
    }

    fun finishDetection(
        input: PreparedLiteRtDetectionInput,
        raw: FloatArray,
        startedAt: Long,
    ): LiteRtDetectionResult {
        val side = detInputSide
        require(raw.size == side * side) { "Unexpected detection output ${raw.size}" }
        val probMap = Array(side) { y ->
            val row = FloatArray(side)
            System.arraycopy(raw, y * side, row, 0, side)
            var x = 0
            while (x < side) {
                if (!row[x].isFinite()) {
                    throw IllegalArgumentException("Non-finite detection probability")
                }
                x++
            }
            row
        }
        return LiteRtDetectionResult(
            probMap = probMap,
            inputWidth = side,
            inputHeight = side,
            outputWidth = side,
            outputHeight = side,
            contentWidth = input.contentWidth,
            contentHeight = input.contentHeight,
            padX = input.padX,
            padY = input.padY,
            ratioX = input.ratioX,
            ratioY = input.ratioY,
            elapsedMs = SystemClock.elapsedRealtime() - startedAt,
        )
    }

    fun detect(bitmap: Bitmap): LiteRtDetectionResult {
        check(!closed) { "LiteRT OCR engine is closed" }
        val startedAt = SystemClock.elapsedRealtime()
        val preprocessed = prepareDetectionInput(bitmap)
        val raw = awaitFuture(submitDetection(preprocessed))
        return finishDetection(preprocessed, raw, startedAt)
    }

    fun prepareRecognitionInput(crop: Bitmap): PreparedLiteRtRecognitionInput {
        check(!closed) { "LiteRT OCR engine is closed" }
        val requiredWidth = ceil(
            LiteRtOcrSizing.TARGET_HEIGHT * crop.width / crop.height.toDouble()
        ).toInt().coerceAtLeast(1)
        val size = LiteRtOcrSizing.recognitionSize(crop.width, crop.height, recBuckets)
        val resized = if (crop.width == size.contentWidth && crop.height == LiteRtOcrSizing.TARGET_HEIGHT) {
            crop
        } else {
            Bitmap.createScaledBitmap(
                crop,
                size.contentWidth,
                LiteRtOcrSizing.TARGET_HEIGHT,
                true,
            )
        }
        val tensor = try {
            recognitionInput(resized, size)
        } finally {
            if (resized !== crop) resized.recycle()
        }
        return PreparedLiteRtRecognitionInput(
            tensor = tensor,
            size = size,
            requiredWidth = requiredWidth,
        )
    }

    fun submitRecognition(input: PreparedLiteRtRecognitionInput): Future<LiteRtRawRecognition> {
        check(!closed) { "LiteRT OCR engine is closed" }
        return worker.submit {
            val output = recognitionSession(input.size.bucketWidth).run(input.tensor)
            LiteRtRawRecognition(output, charset())
        }
    }

    fun decodeRecognition(
        input: PreparedLiteRtRecognitionInput,
        raw: LiteRtRawRecognition,
        startedAt: Long,
    ): LiteRtRecognitionResult {
        val probabilities = raw.probabilities
        val classes = raw.classes
        require(probabilities.size % classes.size == 0) {
            "Recognition output ${probabilities.size} is not a multiple of ${classes.size}"
        }
        val decoded = decodeCtc(probabilities, classes)
        return LiteRtRecognitionResult(
            text = decoded.text,
            score = decoded.score,
            steps = probabilities.size / classes.size,
            numClasses = classes.size,
            nonBlankSteps = decoded.nonBlankSteps,
            emittedChars = decoded.emittedChars,
            bucketWidth = input.size.bucketWidth,
            contentWidth = input.size.contentWidth,
            requiredWidth = input.requiredWidth,
            widthCapped = input.requiredWidth > input.size.bucketWidth,
            elapsedMs = SystemClock.elapsedRealtime() - startedAt,
        )
    }

    fun recognize(crop: Bitmap): LiteRtRecognitionResult {
        check(!closed) { "LiteRT OCR engine is closed" }
        val startedAt = SystemClock.elapsedRealtime()
        val input = prepareRecognitionInput(crop)
        val raw = awaitFuture(submitRecognition(input))
        return decodeRecognition(input, raw, startedAt)
    }

    private fun detectionSession(): LiteRtSession {
        detSession?.let { return it }
        val side = detInputSide
        return LiteRtSession(
            file = files.det,
            inputShape = listOf(1, 3, side, side),
            allowedOutputShapes = listOf(listOf(1, 1, side, side), listOf(1, side, side, 1)),
            precision = CompiledModel.GpuOptions.Precision.FP32,
            backend = backend,
            cacheDir = cacheDir,
        ).also {
            detSession = it
            Timber.i("LiteRtOCR det ready side=%d file=%s size=%dKB", side, it.fileName, it.fileBytes / 1024)
        }
    }

    private fun recognitionSession(bucketWidth: Int): LiteRtSession {
        recSessions[bucketWidth]?.let { return it }
        val classes = charset().size
        val expectedInputShape = if (recInputNhwc) {
            listOf(1, LiteRtOcrSizing.TARGET_HEIGHT, bucketWidth, 3)
        } else {
            listOf(1, 3, LiteRtOcrSizing.TARGET_HEIGHT, bucketWidth)
        }
        return LiteRtSession(
            file = checkNotNull(files.rec[bucketWidth]) { "Missing LiteRT rec model $bucketWidth" },
            inputShape = expectedInputShape,
            allowedOutputShapes = listOf(listOf(1, bucketWidth / 8, classes)),
            precision = CompiledModel.GpuOptions.Precision.FP32,
            backend = backend,
            cacheDir = cacheDir,
        ).also {
            recSessions[bucketWidth] = it
            Timber.i(
                "LiteRtOCR rec ready bucket=%d classes=%d file=%s size=%dKB",
                bucketWidth,
                classes,
                it.fileName,
                it.fileBytes / 1024,
            )
        }
    }

    private fun charset(): List<String> {
        charset?.let { return it }
        val parsed = JSONArray(files.charset.readText(Charsets.UTF_8)).let { array ->
            List(array.length()) { index -> array.getString(index) }
        }
        require(parsed.size > 1) { "LiteRT charset is empty" }
        require(parsed.first() == "blank") { "LiteRT charset must start with blank" }
        charset = parsed
        return parsed
    }

    /**
     * 等比缩放到 640×640，剩余区域填黑（与 LiteRT Community 模型导出/参考实现一致）。
     * DBNet 只在内容区产生概率，后处理时再用 [PreparedLiteRtDetectionInput] 的几何映射回原图。
     */
    private fun preprocessDetection(bitmap: Bitmap): PreparedLiteRtDetectionInput {
        val side = detInputSide
        val srcW = bitmap.width
        val srcH = bitmap.height
        require(srcW > 0 && srcH > 0) { "Source bitmap is empty" }
        val scale = min(side.toFloat() / srcW, side.toFloat() / srcH)
        val contentWidth = (srcW * scale).roundToInt().coerceIn(1, side)
        val contentHeight = (srcH * scale).roundToInt().coerceIn(1, side)
        val padX = ((side - contentWidth) / 2f).coerceAtLeast(0f)
        val padY = ((side - contentHeight) / 2f).coerceAtLeast(0f)

        val padded = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
        try {
            val canvas = Canvas(padded)
            canvas.drawColor(Color.BLACK)
            canvas.drawBitmap(
                bitmap,
                null,
                RectF(padX, padY, padX + contentWidth, padY + contentHeight),
                Paint(Paint.FILTER_BITMAP_FLAG),
            )
            val pixels = IntArray(side * side)
            padded.getPixels(pixels, 0, side, 0, 0, side, side)
            return PreparedLiteRtDetectionInput(
                tensor = pixelsToDetectionTensor(pixels, side),
                contentWidth = contentWidth,
                contentHeight = contentHeight,
                padX = padX,
                padY = padY,
                ratioX = contentWidth.toFloat() / srcW,
                ratioY = contentHeight.toFloat() / srcH,
            )
        } finally {
            padded.recycle()
        }
    }

    /** ARGB → NCHW BGR，ImageNet mean/std（与 ONNX det 路径相同）。 */
    private fun pixelsToDetectionTensor(pixels: IntArray, side: Int): FloatArray {
        val plane = side * side
        val output = FloatArray(3 * plane)
        val scaleB = 1f / (255f * DET_STD[0])
        val scaleG = 1f / (255f * DET_STD[1])
        val scaleR = 1f / (255f * DET_STD[2])
        val biasB = DET_MEAN[0] / DET_STD[0]
        val biasG = DET_MEAN[1] / DET_STD[1]
        val biasR = DET_MEAN[2] / DET_STD[2]
        val plane2 = 2 * plane
        var index = 0
        while (index < plane) {
            val pixel = pixels[index]
            output[index] = (pixel and 0xFF) * scaleB - biasB
            output[plane + index] = ((pixel shr 8) and 0xFF) * scaleG - biasG
            output[plane2 + index] = ((pixel shr 16) and 0xFF) * scaleR - biasR
            index++
        }
        return output
    }

    /**
     * 裁剪到 48 高、[LiteRtRecognitionSize.contentWidth] 宽，放入固定宽度的 NCHW 张量；
     * 右侧补零（归一化空间里的中性值），BGR、[-1,1]。
     */
    private fun recognitionInput(bitmap: Bitmap, size: LiteRtRecognitionSize): FloatArray {
        val height = LiteRtOcrSizing.TARGET_HEIGHT
        val width = size.bucketWidth
        val contentWidth = size.contentWidth
        val pixels = IntArray(contentWidth * height)
        bitmap.getPixels(pixels, 0, contentWidth, 0, 0, contentWidth, height)
        val plane = width * height
        val output = FloatArray(3 * plane)
        val scale = 2f / 255f
        if (recInputNhwc) {
            for (y in 0 until height) {
                val row = y * contentWidth
                val outRow = y * width * 3
                for (x in 0 until contentWidth) {
                    val pixel = pixels[row + x]
                    val index = outRow + x * 3
                    output[index] = (pixel and 0xFF) * scale - 1f
                    output[index + 1] = ((pixel shr 8) and 0xFF) * scale - 1f
                    output[index + 2] = ((pixel shr 16) and 0xFF) * scale - 1f
                }
            }
        } else {
            val plane2 = 2 * plane
            for (y in 0 until height) {
                val row = y * contentWidth
                val outRow = y * width
                for (x in 0 until contentWidth) {
                    val pixel = pixels[row + x]
                    val index = outRow + x
                    output[index] = (pixel and 0xFF) * scale - 1f
                    output[plane + index] = ((pixel shr 8) and 0xFF) * scale - 1f
                    output[plane2 + index] = ((pixel shr 16) and 0xFF) * scale - 1f
                }
            }
        }
        return output
    }

    private data class DecodedCtc(
        val text: String,
        val score: Float,
        val nonBlankSteps: Int,
        val emittedChars: Int,
    )

    /** characters.json 本身就是完整类别表：索引 0 = blank，直接按索引取字符。 */
    private fun decodeCtc(probabilities: FloatArray, classes: List<String>): DecodedCtc {
        val numClasses = classes.size
        val text = StringBuilder()
        var previous = -1
        var score = 0.0
        var emitted = 0
        var nonBlankSteps = 0
        var offset = 0
        val total = probabilities.size
        while (offset < total) {
            var best = 0
            var bestVal = probabilities[offset]
            if (!bestVal.isFinite()) {
                throw IllegalArgumentException("Non-finite recognition probability")
            }
            var index = 1
            while (index < numClasses) {
                val value = probabilities[offset + index]
                if (!value.isFinite()) {
                    throw IllegalArgumentException("Non-finite recognition probability")
                }
                if (value > bestVal) {
                    bestVal = value
                    best = index
                }
                index++
            }
            if (best != 0) nonBlankSteps++
            if (best != 0 && best != previous) {
                text.append(classes[best])
                score += bestVal
                emitted++
            }
            previous = best
            offset += numClasses
        }
        return DecodedCtc(
            text = text.toString(),
            score = if (emitted == 0) 0f else (score / emitted).toFloat(),
            nonBlankSteps = nonBlankSteps,
            emittedChars = emitted,
        )
    }

    override fun close() {
        if (closed) return
        closed = true
        try {
            worker.call {
                detSession?.close()
                detSession = null
                recSessions.values.forEach { it.close() }
                recSessions.clear()
            }
        } finally {
            worker.close()
        }
    }

    private class LiteRtSession(
        file: File,
        inputShape: List<Int>,
        allowedOutputShapes: List<List<Int>>,
        precision: CompiledModel.GpuOptions.Precision,
        backend: CompiledModel.GpuOptions.Backend,
        cacheDir: File?,
    ) : AutoCloseable {
        val fileName: String = file.name
        val fileBytes: Long = file.length()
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
                val inputType = firstTensorType(listOf("args_0", "x")) { name ->
                    compiled.getInputTensorType(name)
                }
                val outputType = firstTensorType(listOf("output_0", "fetch_name_0", "Identity")) { name ->
                    compiled.getOutputTensorType(name)
                }
                require(
                    inputType.elementType == TensorType.ElementType.FLOAT &&
                        inputType.layout?.dimensions == inputShape
                ) { "Unexpected LiteRT input tensor ${inputType.layout?.dimensions} expected $inputShape" }
                require(
                    outputType.elementType == TensorType.ElementType.FLOAT &&
                        outputType.layout?.dimensions in allowedOutputShapes
                ) { "Unexpected LiteRT output tensor ${outputType.layout?.dimensions} expected one of $allowedOutputShapes" }
                inputs = compiled.createInputBuffers()
                outputs = compiled.createOutputBuffers()
                require(inputs.size == 1 && outputs.size == 1) {
                    "Expected one LiteRT input and output"
                }
            } catch (failure: Throwable) {
                close()
                throw failure
            }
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

        fun run(input: FloatArray): FloatArray {
            inputs.single().writeFloat(input)
            checkNotNull(model).run(inputs, outputs)
            return outputs.single().readFloat()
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

    /** 创建/推理/释放 LiteRT GPU 资源的唯一线程。 */
    private class LiteRtModelThread : AutoCloseable {
        private val executor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "paddle-litert-gpu").apply { isDaemon = true }
        }

        fun <T> submit(block: () -> T): Future<T> = executor.submit(Callable { block() })

        fun <T> call(block: () -> T): T = awaitFuture(submit(block))

        override fun close() {
            executor.shutdown()
        }
    }

    companion object {
        private val DET_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val DET_STD = floatArrayOf(0.229f, 0.224f, 0.225f)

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
