package com.gameocr.app.util

import java.io.File

internal object CpuThreadPolicy {
    const val MAX_INFERENCE_THREADS = 6
    private const val FALLBACK_PERF_CORE_CAP = 4
    private const val HETEROGENEOUS_FREQ_RATIO = 1.15

    fun select(availableProcessors: Int): Int = when (availableProcessors.coerceAtLeast(1)) {
        1 -> 1
        2 -> 2
        in 3..4 -> 2
        in 5..6 -> 4
        else -> MAX_INFERENCE_THREADS
    }

    /**
     * Selects thread count matching performance (big/prime) cores on heterogeneous big.LITTLE SoCs
     * so ONNX Runtime intra-op barriers do not stall on slow LITTLE cores.
     */
    fun selectPerformanceCoreThreads(
        maxFreqsKHz: List<Long>,
        availableProcessors: Int,
    ): Int {
        val fallback = select(availableProcessors).coerceAtMost(FALLBACK_PERF_CORE_CAP)
        val valid = maxFreqsKHz.filter { it > 0L }
        if (valid.size < 2) return fallback
        val minFreq = valid.min()
        val maxFreq = valid.max()
        val threshold = (minFreq * HETEROGENEOUS_FREQ_RATIO).toLong()
        if (maxFreq <= threshold) {
            // Homogeneous / all-big-core topology (e.g. Dimensity 9300 / Snapdragon 8 Elite).
            return select(availableProcessors)
        }
        val perfCores = valid.count { it > threshold }
        return perfCores.coerceIn(1, MAX_INFERENCE_THREADS)
    }

    fun availableProcessors(): Int = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)

    fun current(): Int = select(availableProcessors())

    private val cachedPerformanceCoreThreads: Int by lazy {
        val cpus = availableProcessors()
        val freqs = readCpuMaxFreqsKHz(cpus)
        selectPerformanceCoreThreads(freqs, cpus)
    }

    fun performanceCoreThreads(): Int = cachedPerformanceCoreThreads

    private fun readCpuMaxFreqsKHz(cpuCount: Int): List<Long> {
        val out = ArrayList<Long>(cpuCount)
        for (cpu in 0 until cpuCount) {
            val freq = runCatching {
                File("/sys/devices/system/cpu/cpu$cpu/cpufreq/cpuinfo_max_freq")
                    .takeIf(File::isFile)
                    ?.readText()
                    ?.trim()
                    ?.toLongOrNull()
            }.getOrNull()
            if (freq != null && freq > 0L) {
                out += freq
            }
        }
        return out
    }
}
