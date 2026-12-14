package com.gameocr.app.ocr

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * 探索性探针：比较 ONNX Runtime 的 CPU / XNNPACK / NNAPI 后端在 manga-ocr 模型上的
 * 创建与推理耗时。结果只打印，不做断言；用来决定值不值得接入。
 */
@RunWith(AndroidJUnit4::class)
class OnnxBackendProbeTest {

    @Test
    fun probeEncoderBackends() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val model = File(context.filesDir, "models/manga_ocr/encoder_model.onnx")
        assumeTrue("manga-ocr encoder missing", model.isFile)
        val env = OrtEnvironment.getEnvironment()

        fun options(configure: OrtSession.SessionOptions.() -> Unit): OrtSession.SessionOptions =
            OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(6)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                configure()
            }

        val backends = listOf<Pair<String, () -> OrtSession.SessionOptions>>(
            "cpu" to { options { } },
            "xnnpack" to { options { addXnnpack(emptyMap()) } },
            "nnapi" to { options { addNnapi() } },
        )
        val inputName = runCatching {
            env.createSession(model.absolutePath, options { }).use { it.inputNames.first() }
        }.getOrNull() ?: return
        println("OnnxProbe encoder input=$inputName")

        backends.forEach { (name, factory) ->
            val opts = runCatching { factory() }.getOrElse {
                println("OnnxProbe encoder backend=$name UNAVAILABLE: ${it.message}")
                return@forEach
            }
            var session: OrtSession? = null
            try {
                val createStarted = System.nanoTime()
                session = env.createSession(model.absolutePath, opts)
                val createMs = (System.nanoTime() - createStarted) / 1_000_000
                val info = (session.inputInfo[inputName] as ai.onnxruntime.NodeInfo).info as TensorInfo
                // ViT 编码器输入固定 [1,3,224,224]；不用导出的动态占位值。
                println("OnnxProbe encoder RAW shape=${info.shape.joinToString(",")} type=${info.type}")
                val dims = longArrayOf(1L, 3L, 224L, 224L)
                val count = dims.fold(1L) { acc, d -> acc * d }.toInt()
                val tensor = OnnxTensor.createTensor(
                    env,
                    FloatBuffer.allocate(count),
                    dims,
                )
                try {
                    repeat(2) { session.run(mapOf(inputName to tensor)).close() }
                    val times = LongArray(5)
                    repeat(5) { index ->
                        val started = System.nanoTime()
                        session.run(mapOf(inputName to tensor)).close()
                        times[index] = (System.nanoTime() - started) / 1_000_000
                    }
                    times.sort()
                    println("OnnxProbe encoder backend=$name createMs=$createMs medianRunMs=${times[2]} all=${times.joinToString(",")}")
                } finally {
                    tensor.close()
                }
            } catch (t: Throwable) {
                println("OnnxProbe encoder backend=$name FAILED ${t.javaClass.simpleName}: ${t.message}")
            } finally {
                runCatching { session?.close() }
                runCatching { opts.close() }
            }
        }
    }

    @Test
    fun probeDecoderBackends() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val model = File(context.filesDir, "models/manga_ocr/decoder_model.onnx")
        assumeTrue("manga-ocr decoder missing", model.isFile)
        val env = OrtEnvironment.getEnvironment()

        fun options(configure: OrtSession.SessionOptions.() -> Unit): OrtSession.SessionOptions =
            OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(6)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                configure()
            }

        listOf<Pair<String, () -> OrtSession.SessionOptions>>(
            "cpu" to { options { } },
            "xnnpack" to { options { addXnnpack(emptyMap()) } },
            "nnapi" to { options { addNnapi() } },
        ).forEach { (name, factory) ->
            val opts = runCatching { factory() }.getOrElse {
                println("OnnxProbe decoder backend=$name UNAVAILABLE: ${it.message}")
                return@forEach
            }
            var session: OrtSession? = null
            try {
                val createStarted = System.nanoTime()
                session = env.createSession(model.absolutePath, opts)
                val createMs = (System.nanoTime() - createStarted) / 1_000_000
                val inputs = mutableMapOf<String, OnnxTensor>()
                session.inputInfo.forEach { (inputName, value) ->
                    val info = (value as ai.onnxruntime.NodeInfo).info as TensorInfo
                    val dims = info.shape.map { if (it > 0) it else 1L }
                    val count = dims.fold(1L) { acc, d -> acc * d }.toInt()
                    inputs[inputName] = when (info.type) {
                        OnnxJavaType.FLOAT -> OnnxTensor.createTensor(
                            env, FloatBuffer.allocate(count), dims.toLongArray(),
                        )
                        else -> OnnxTensor.createTensor(
                            env, LongBuffer.allocate(count), dims.toLongArray(),
                        )
                    }
                }
                try {
                    repeat(2) { session.run(inputs).close() }
                    val times = LongArray(5)
                    repeat(5) { index ->
                        val started = System.nanoTime()
                        session.run(inputs).close()
                        times[index] = (System.nanoTime() - started) / 1_000_000
                    }
                    times.sort()
                    println("OnnxProbe decoder backend=$name createMs=$createMs medianRunMs=${times[2]} all=${times.joinToString(",")} inputs=${inputs.keys}")
                } finally {
                    inputs.values.forEach { it.close() }
                }
            } catch (t: Throwable) {
                println("OnnxProbe decoder backend=$name FAILED ${t.javaClass.simpleName}: ${t.message}")
            } finally {
                runCatching { session?.close() }
                runCatching { opts.close() }
            }
        }
    }
}
