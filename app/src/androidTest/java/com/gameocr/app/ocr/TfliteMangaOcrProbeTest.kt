package com.gameocr.app.ocr

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * 探索性探针：在真机上对比 bluolightning/manga-ocr-tflite 的 2025 模型在 LiteRT CPU/GPU 上的
 * encoder + decoder 耗时。只打印，不做断言。模型需预先放进 files/models/mocr_tflite：
 *   mocr_2025_encoder_fp32.tflite
 *   mocr_2025_decoder_float32.tflite
 *   mocr_2025_embeddings_float32.bin
 */
@RunWith(AndroidJUnit4::class)
class TfliteMangaOcrProbeTest {

    @Test
    fun probeTflite2025CpuAndGpu() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val dir = File(context.filesDir, "models/mocr_tflite")
        val encoderFile = File(dir, "mocr_2025_encoder_fp32.tflite")
        val decoderFile = File(dir, "mocr_2025_decoder_float32.tflite")
        val embeddingsFile = File(dir, "mocr_2025_embeddings_float32.bin")
        assumeTrue(
            "TFLite models are not installed",
            encoderFile.isFile && decoderFile.isFile && embeddingsFile.isFile,
        )

        val embeddings = run {
            val bytes = embeddingsFile.readBytes()
            val floats = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            FloatArray(floats.remaining()).also(floats::get)
        }
        val vocab = 6144
        val hidden = 768
        val sequence = 300
        require(embeddings.size == vocab * hidden) { "Unexpected embeddings size" }

        for (accelerator in listOf(Accelerator.CPU, Accelerator.GPU)) {
            var encoder: CompiledModel? = null
            var decoder: CompiledModel? = null
            var encoderInputs: List<TensorBuffer> = emptyList()
            var encoderOutputs: List<TensorBuffer> = emptyList()
            var decoderInputs: List<TensorBuffer> = emptyList()
            var decoderOutputs: List<TensorBuffer> = emptyList()
            try {
                val encodeStart = System.nanoTime()
                encoder = compile(encoderFile, accelerator)
                encoderInputs = encoder.createInputBuffers()
                encoderOutputs = encoder.createOutputBuffers()
                val encodeCreateMs = (System.nanoTime() - encodeStart) / 1_000_000
                println("TfliteMocr probe accelerator=$accelerator encoderCreateMs=$encodeCreateMs inputs=${encoderInputs.size}")
            } catch (t: Throwable) {
                println("TfliteMocr probe accelerator=$accelerator encoder FAILED ${t.javaClass.simpleName}: ${t.message}")
                continue
            }
            try {
                val decodeStart = System.nanoTime()
                decoder = compile(decoderFile, accelerator)
                decoderInputs = decoder.createInputBuffers()
                decoderOutputs = decoder.createOutputBuffers()
                val decodeCreateMs = (System.nanoTime() - decodeStart) / 1_000_000
                println("TfliteMocr probe accelerator=$accelerator decoderCreateMs=$decodeCreateMs inputs=${decoderInputs.size} outputs=${decoderOutputs.size}")
            } catch (t: Throwable) {
                println("TfliteMocr probe accelerator=$accelerator decoder FAILED ${t.javaClass.simpleName}: ${t.message}")
                runCatching { encoder.close() }
                continue
            }

            try {
                // Encoder: input NHWC 224x224x3, normalized (x/255 - 0.5) / 0.5.
                val pixels = FloatArray(224 * 224 * 3) { 0f }
                encoderInputs.single().writeFloat(pixels)
                repeat(2) { encoder.run(encoderInputs, encoderOutputs) }
                val encoderTimes = LongArray(5)
                repeat(5) { index ->
                    val started = System.nanoTime()
                    encoder.run(encoderInputs, encoderOutputs)
                    encoderTimes[index] = (System.nanoTime() - started) / 1_000_000
                }
                encoderTimes.sort()
                val hiddenStates = encoderOutputs.single().readFloat()
                println(
                    "TfliteMocr probe accelerator=$accelerator encoder medianMs=${encoderTimes[2]} " +
                        "all=${encoderTimes.joinToString(",")} hidden=${hiddenStates.size}"
                )

                val encoderHidden = FloatArray(hidden * 197)
                hiddenStates.copyInto(encoderHidden, 0, 0, minOf(hiddenStates.size, encoderHidden.size))
                val mask = FloatArray(sequence)
                val inputsEmbeds = FloatArray(sequence * hidden)
                var token = 2 // decoder_start_token_id
                embeddings.copyInto(
                    destination = inputsEmbeds,
                    destinationOffset = 0,
                    startIndex = token * hidden,
                    endIndex = token * hidden + hidden,
                )
                mask[0] = 1f
                val stepTimes = LongArray(10)
                var steps = 0
                for (step in 0 until 10) {
                    decoderInputs[0].writeFloat(encoderHidden)
                    decoderInputs[1].writeFloat(mask)
                    decoderInputs[2].writeFloat(inputsEmbeds)
                    val started = System.nanoTime()
                    decoder.run(decoderInputs, decoderOutputs)
                    stepTimes[step] = (System.nanoTime() - started) / 1_000_000
                    val logits = decoderOutputs.single().readFloat()
                    var best = 0
                    val base = step * vocab
                    for (index in 1 until vocab) {
                        if (logits[base + index] > logits[base + best]) best = index
                    }
                    steps = step + 1
                    token = best
                    if (token == 0 || token == 3 || step + 1 >= sequence) break
                    val next = (step + 1) * hidden
                    val source = token * hidden
                    for (i in 0 until hidden) inputsEmbeds[next + i] = embeddings[source + i]
                    mask[step + 1] = 1f
                }
                val sorted = stepTimes.copyOf(steps).also { it.sort() }
                println(
                    "TfliteMocr probe accelerator=$accelerator decoderSteps=$steps " +
                        "medianMs=${sorted[sorted.size / 2]} all=${stepTimes.take(steps).joinToString(",")}"
                )
            } catch (t: Throwable) {
                println("TfliteMocr probe accelerator=$accelerator RUN FAILED ${t.javaClass.simpleName}: ${t.message}")
            } finally {
                runCatching { decoderInputs.forEach(TensorBuffer::close) }
                runCatching { decoderOutputs.forEach(TensorBuffer::close) }
                runCatching { decoder?.close() }
                runCatching { encoderInputs.forEach(TensorBuffer::close) }
                runCatching { encoderOutputs.forEach(TensorBuffer::close) }
                runCatching { encoder?.close() }
            }
        }
    }

    private fun compile(file: File, accelerator: Accelerator): CompiledModel =
        CompiledModel.create(
            file.absolutePath,
            CompiledModel.Options(accelerator).apply {
                if (accelerator == Accelerator.GPU) {
                    gpuOptions = CompiledModel.GpuOptions(
                        precision = CompiledModel.GpuOptions.Precision.FP32,
                    )
                }
            },
        )
}
