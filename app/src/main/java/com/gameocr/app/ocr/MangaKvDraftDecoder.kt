package com.gameocr.app.ocr

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.os.SystemClock
import com.gameocr.app.util.InferenceTiming
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * KV-cached INT8 draft decoder for manga-ocr speculative decoding.
 *
 * Precomputes cross-attention K/V once per encoded batch (`decoder_cross_kv.int8_pc.onnx`),
 * then runs single-token autoregressive steps (`decoder_step_kv.int8_pc.onnx`) carrying
 * 2-layer self-attention KV states forward without recomputing prefixes or cross-K/V.
 *
 * Output tokens are still verified in a single batched pass by the FP32 reference decoder,
 * preserving bit-identical greedy output.
 */
internal class MangaKvDraftDecoder(
    private val environment: OrtEnvironment,
    private val crossKvSession: OrtSession,
    private val stepKvSession: OrtSession,
    private val maxTokens: Int,
    private val endTokenId: Int,
) {
    class Stats {
        var crossKvRunUs: Long = 0L
        var stepRunUs: Long = 0L
        var stepCount: Int = 0
        var kvCompactUs: Long = 0L
        var logitsArgmaxUs: Long = 0L
    }

    /** Per-batch precomputed cross-attention K/V tensors `[B, 12, 64, S_enc]` / `[B, 12, S_enc, 64]`. */
    inner class BatchSession(
        encoderHidden: OnnxTensor,
        private val rowCount: Int,
        val stats: Stats = Stats(),
    ) : Closeable {
        private val crossResult: OrtSession.Result
        private val baseCross: CrossKvTensors
        private val compactedCross = mutableMapOf<List<Int>, OwnedCrossKvTensors>()
        private val idsBuf: LongBuffer = directLongBuffer(rowCount)
        private val posBuf: LongBuffer = directLongBuffer(rowCount)
        private var logitsScratch: FloatArray = FloatArray(0)
        private val feedsMap = HashMap<String, OnnxTensor>(16)

        init {
            val t0 = SystemClock.elapsedRealtimeNanos()
            crossResult = crossKvSession.run(mapOf(IN_ENCODER_HIDDEN to encoderHidden))
            stats.crossKvRunUs += InferenceTiming.elapsedUs(t0, SystemClock.elapsedRealtimeNanos())
            baseCross = CrossKvTensors(
                k0 = crossResult[OUT_CROSS_K0].get() as OnnxTensor,
                v0 = crossResult[OUT_CROSS_V0].get() as OnnxTensor,
                k1 = crossResult[OUT_CROSS_K1].get() as OnnxTensor,
                v1 = crossResult[OUT_CROSS_V1].get() as OnnxTensor,
            )
        }

        fun asDrafter(): MangaSpeculativeDecoding.Drafter =
            MangaSpeculativeDecoding.Drafter { rows, prefixes, maxNewTokens, checkActive ->
                draft(rows, prefixes, maxNewTokens, checkActive)
            }

        private fun crossFor(rows: IntArray): CrossKvTensors {
            if (rows.size == rowCount && rows.indices.all { rows[it] == it }) {
                return baseCross
            }
            return compactedCross.getOrPut(rows.toList()) {
                val t0 = SystemClock.elapsedRealtimeNanos()
                val k0 = compactRows(baseCross.k0, rows)
                val v0 = compactRows(baseCross.v0, rows)
                val k1 = compactRows(baseCross.k1, rows)
                val v1 = compactRows(baseCross.v1, rows)
                stats.kvCompactUs += InferenceTiming.elapsedUs(t0, SystemClock.elapsedRealtimeNanos())
                OwnedCrossKvTensors(k0, v0, k1, v1)
            }.tensors
        }

        private fun draft(
            rows: IntArray,
            prefixes: List<IntArray>,
            maxNewTokens: IntArray,
            checkActive: () -> Unit,
        ): Pair<List<MangaSpeculativeDecoding.Draft>, Int> {
            val n = rows.size
            if (n == 0) return emptyList<MangaSpeculativeDecoding.Draft>() to 0
            // Group by prefix length so every batch step has uniform sequence position with zero padding.
            val firstLen = prefixes[0].size
            val uniformLength = prefixes.all { it.size == firstLen }
            if (uniformLength) {
                return draftUniform(rows, prefixes, maxNewTokens, checkActive)
            }
            val out = arrayOfNulls<MangaSpeculativeDecoding.Draft>(n)
            var totalCalls = 0
            val groups = (0 until n).groupBy { prefixes[it].size }
            for ((_, groupIndices) in groups) {
                val subRows = IntArray(groupIndices.size) { rows[groupIndices[it]] }
                val subPrefixes = groupIndices.map { prefixes[it] }
                val subMaxNew = IntArray(groupIndices.size) { maxNewTokens[groupIndices[it]] }
                val (subDrafts, subCalls) = draftUniform(subRows, subPrefixes, subMaxNew, checkActive)
                totalCalls += subCalls
                groupIndices.forEachIndexed { localIdx, origIdx ->
                    out[origIdx] = subDrafts[localIdx]
                }
            }
            return out.map { checkNotNull(it) } to totalCalls
        }

        private fun draftUniform(
            rows: IntArray,
            prefixes: List<IntArray>,
            maxNewTokens: IntArray,
            checkActive: () -> Unit,
        ): Pair<List<MangaSpeculativeDecoding.Draft>, Int> {
            val n = rows.size
            val prefixLen = prefixes[0].size
            val ids = prefixes.map { it.copyOf(maxTokens + 1) }
            val lengths = IntArray(n) { prefixLen }
            val generated = IntArray(n)
            val ended = BooleanArray(n)
            var calls = 0

            // Keep batch width fixed during a draft round: for B <= 4 at T=1 the INT8 draft step is
            // memory-bandwidth bound on the 41MB weights, so skipping mid-draft cross/self KV compaction
            // avoids ~40ms of DirectByteBuffer copies while finished rows are simply masked out.
            val active = IntArray(n) { it }
            val rowRunning = BooleanArray(n) { idx ->
                lengths[idx] <= maxTokens && generated[idx] < maxNewTokens[idx]
            }
            var runningCount = rowRunning.count { it }
            if (runningCount == 0) {
                return (0 until n).map { MangaSpeculativeDecoding.Draft(ids[it].copyOf(lengths[it]), false) } to 0
            }

            var kvState: KvState = createEmptyKvState(active.size)
            try {
                // Prefill prefix[0 .. prefixLen - 2] if prefixLen > 1 (skipped on Round 1 where prefix is [CLS]).
                for (pos in 0 until prefixLen - 1) {
                    checkActive()
                    val stepTokens = LongArray(active.size) { prefixes[active[it]][pos].toLong() }
                    val nextKv = runStep(
                        activeRows = rows,
                        tokens = stepTokens,
                        position = pos.toLong(),
                        past = kvState,
                        computeArgmax = false,
                    )
                    calls++
                    kvState.close()
                    kvState = nextKv.kvState
                }

                // Autoregressive generation starting from the last token of the prefix at position prefixLen - 1.
                var pos = prefixLen - 1
                val curTokens = LongArray(active.size) { prefixes[active[it]][pos].toLong() }
                while (runningCount > 0) {
                    checkActive()
                    val step = runStep(
                        activeRows = rows,
                        tokens = curTokens,
                        position = pos.toLong(),
                        past = kvState,
                        computeArgmax = true,
                    )
                    calls++
                    kvState.close()
                    kvState = step.kvState

                    val predicted = checkNotNull(step.predictedTokens)
                    for (localIdx in 0 until n) {
                        if (!rowRunning[localIdx]) {
                            curTokens[localIdx] = 0L
                            continue
                        }
                        val nextId = predicted[localIdx]
                        if (nextId == endTokenId) {
                            ended[localIdx] = true
                            rowRunning[localIdx] = false
                            runningCount--
                            curTokens[localIdx] = 0L
                        } else {
                            ids[localIdx][lengths[localIdx]++] = nextId
                            generated[localIdx]++
                            if (lengths[localIdx] > maxTokens || generated[localIdx] >= maxNewTokens[localIdx]) {
                                rowRunning[localIdx] = false
                                runningCount--
                                curTokens[localIdx] = 0L
                            } else {
                                curTokens[localIdx] = nextId.toLong()
                            }
                        }
                    }
                    pos++
                }
            } finally {
                kvState.close()
            }

            return (0 until n).map {
                MangaSpeculativeDecoding.Draft(ids[it].copyOf(lengths[it]), ended[it])
            } to calls
        }

        private fun runStep(
            activeRows: IntArray,
            tokens: LongArray,
            position: Long,
            past: KvState,
            computeArgmax: Boolean,
        ): StepOutput {
            val batch = activeRows.size
            val cross = crossFor(activeRows)
            idsBuf.clear()
            for (i in 0 until batch) idsBuf.put(tokens[i])
            idsBuf.flip()
            posBuf.clear()
            for (i in 0 until batch) posBuf.put(position)
            posBuf.flip()
            val shape = longArrayOf(batch.toLong(), 1L)
            OnnxTensor.createTensor(environment, idsBuf, shape).use { inputIdsTensor ->
                OnnxTensor.createTensor(environment, posBuf, shape).use { posIdsTensor ->
                    feedsMap.clear()
                    feedsMap[IN_INPUT_IDS] = inputIdsTensor
                    feedsMap[IN_POSITION_IDS] = posIdsTensor
                    feedsMap[IN_PAST_K0] = past.k0
                    feedsMap[IN_PAST_V0] = past.v0
                    feedsMap[IN_PAST_K1] = past.k1
                    feedsMap[IN_PAST_V1] = past.v1
                    feedsMap[OUT_CROSS_K0] = cross.k0
                    feedsMap[OUT_CROSS_V0] = cross.v0
                    feedsMap[OUT_CROSS_K1] = cross.k1
                    feedsMap[OUT_CROSS_V1] = cross.v1
                    val tRun = SystemClock.elapsedRealtimeNanos()
                    val result = stepKvSession.run(feedsMap)
                    stats.stepRunUs += InferenceTiming.elapsedUs(tRun, SystemClock.elapsedRealtimeNanos())
                    stats.stepCount++
                    try {
                        val predicted = if (computeArgmax) {
                            val tArg = SystemClock.elapsedRealtimeNanos()
                            val logitsTensor = result[OUT_LOGITS].get() as OnnxTensor
                            val argmax = argmaxBatch2d(logitsTensor, batch)
                            stats.logitsArgmaxUs += InferenceTiming.elapsedUs(tArg, SystemClock.elapsedRealtimeNanos())
                            argmax
                        } else {
                            null
                        }
                        val nextState = KvState(
                            k0 = result[OUT_PRESENT_K0].get() as OnnxTensor,
                            v0 = result[OUT_PRESENT_V0].get() as OnnxTensor,
                            k1 = result[OUT_PRESENT_K1].get() as OnnxTensor,
                            v1 = result[OUT_PRESENT_V1].get() as OnnxTensor,
                            owner = result,
                        )
                        return StepOutput(predicted, nextState)
                    } catch (t: Throwable) {
                        result.close()
                        throw t
                    }
                }
            }
        }

        private fun createEmptyKvState(batch: Int): KvState {
            val shape = longArrayOf(batch.toLong(), NUM_HEADS.toLong(), 0L, HEAD_DIM.toLong())
            val emptyBuf = ByteBuffer.allocateDirect(0).order(ByteOrder.nativeOrder()).asFloatBuffer()
            val k0 = OnnxTensor.createTensor(environment, emptyBuf, shape)
            val v0 = OnnxTensor.createTensor(environment, emptyBuf, shape)
            val k1 = OnnxTensor.createTensor(environment, emptyBuf, shape)
            val v1 = OnnxTensor.createTensor(environment, emptyBuf, shape)
            return KvState(
                k0 = k0,
                v0 = v0,
                k1 = k1,
                v1 = v1,
                owner = AutoCloseable {
                    runCatching { k0.close() }
                    runCatching { v0.close() }
                    runCatching { k1.close() }
                    runCatching { v1.close() }
                },
            )
        }

        private fun compactKvState(state: KvState, keepLocalIndices: IntArray): KvState {
            val t0 = SystemClock.elapsedRealtimeNanos()
            val k0 = compactRows(state.k0, keepLocalIndices)
            val v0 = compactRows(state.v0, keepLocalIndices)
            val k1 = compactRows(state.k1, keepLocalIndices)
            val v1 = compactRows(state.v1, keepLocalIndices)
            stats.kvCompactUs += InferenceTiming.elapsedUs(t0, SystemClock.elapsedRealtimeNanos())
            return KvState(
                k0 = k0,
                v0 = v0,
                k1 = k1,
                v1 = v1,
                owner = AutoCloseable {
                    runCatching { k0.close() }
                    runCatching { v0.close() }
                    runCatching { k1.close() }
                    runCatching { v1.close() }
                },
            )
        }

        private fun compactRows(source: OnnxTensor, rows: IntArray): OnnxTensor {
            val shape = source.info.shape
            val rowElems = shape.drop(1).fold(1L) { acc, d -> acc * d }.toInt()
            val rowBytes = rowElems * Float.SIZE_BYTES
            val newShape = shape.copyOf().apply { this[0] = rows.size.toLong() }
            val dstBytes = ByteBuffer
                .allocateDirect(rows.size * rowBytes)
                .order(ByteOrder.nativeOrder())
            if (rowBytes > 0) {
                val srcBytes = source.byteBuffer
                for (row in rows) {
                    val start = row * rowBytes
                    val slice = srcBytes.duplicate()
                    slice.position(start)
                    slice.limit(start + rowBytes)
                    dstBytes.put(slice)
                }
            }
            dstBytes.flip()
            return OnnxTensor.createTensor(environment, dstBytes.asFloatBuffer(), newShape)
        }

        private fun argmaxBatch2d(logitsTensor: OnnxTensor, batch: Int): IntArray {
            val shape = logitsTensor.info.shape
            val vocab = shape.last().toInt()
            val total = batch * vocab
            if (logitsScratch.size < total) {
                logitsScratch = FloatArray(total)
            }
            val arr = logitsScratch
            val buf = floatBufferOf(logitsTensor)
            buf.position(0)
            buf.get(arr, 0, total)
            val out = IntArray(batch)
            for (row in 0 until batch) {
                val base = row * vocab
                var bestIdx = 0
                var bestVal = arr[base]
                val end = base + vocab
                var i = base + 1
                while (i < end) {
                    val v = arr[i]
                    if (v > bestVal) {
                        bestVal = v
                        bestIdx = i - base
                    }
                    i++
                }
                out[row] = bestIdx
            }
            return out
        }

        override fun close() {
            compactedCross.values.forEach { runCatching { it.close() } }
            compactedCross.clear()
            runCatching { crossResult.close() }
        }
    }

    private class CrossKvTensors(
        val k0: OnnxTensor,
        val v0: OnnxTensor,
        val k1: OnnxTensor,
        val v1: OnnxTensor,
    )

    private class OwnedCrossKvTensors(
        private val k0: OnnxTensor,
        private val v0: OnnxTensor,
        private val k1: OnnxTensor,
        private val v1: OnnxTensor,
    ) : Closeable {
        val tensors = CrossKvTensors(k0, v0, k1, v1)
        override fun close() {
            runCatching { k0.close() }
            runCatching { v0.close() }
            runCatching { k1.close() }
            runCatching { v1.close() }
        }
    }

    private class KvState(
        val k0: OnnxTensor,
        val v0: OnnxTensor,
        val k1: OnnxTensor,
        val v1: OnnxTensor,
        private val owner: AutoCloseable,
    ) : AutoCloseable {
        override fun close() {
            runCatching { owner.close() }
        }
    }

    private class StepOutput(
        val predictedTokens: IntArray?,
        val kvState: KvState,
    )

    companion object {
        private const val NUM_HEADS = 12
        private const val HEAD_DIM = 64

        const val IN_ENCODER_HIDDEN = "encoder_hidden_states"
        const val IN_INPUT_IDS = "input_ids"
        const val IN_POSITION_IDS = "position_ids"
        const val IN_PAST_K0 = "past_k0"
        const val IN_PAST_V0 = "past_v0"
        const val IN_PAST_K1 = "past_k1"
        const val IN_PAST_V1 = "past_v1"

        const val OUT_CROSS_K0 = "cross_k0"
        const val OUT_CROSS_V0 = "cross_v0"
        const val OUT_CROSS_K1 = "cross_k1"
        const val OUT_CROSS_V1 = "cross_v1"
        const val OUT_LOGITS = "logits"
        const val OUT_PRESENT_K0 = "present_k0"
        const val OUT_PRESENT_V0 = "present_v0"
        const val OUT_PRESENT_K1 = "present_k1"
        const val OUT_PRESENT_V1 = "present_v1"

        private fun directLongBuffer(elements: Int): LongBuffer =
            ByteBuffer.allocateDirect(elements * Long.SIZE_BYTES)
                .order(ByteOrder.nativeOrder())
                .asLongBuffer()

        private fun floatBufferOf(tensor: OnnxTensor): FloatBuffer =
            if (tensor.info.type == OnnxJavaType.FLOAT) {
                tensor.byteBuffer.order(ByteOrder.nativeOrder()).asFloatBuffer()
            } else {
                tensor.floatBuffer
            }
    }
}
