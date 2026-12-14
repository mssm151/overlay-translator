package com.gameocr.app.util

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CpuThreadPolicyTest {

    @Test
    fun select_coversPhoneCoreCountCases() {
        data class Case(
            val name: String,
            val availableProcessors: Int,
            val expectedThreads: Int,
        )

        val cases = listOf(
            Case("invalid negative", -1, 1),
            Case("invalid zero", 0, 1),
            Case("single core", 1, 1),
            Case("dual core", 2, 2),
            Case("three cores", 3, 2),
            Case("four cores", 4, 2),
            Case("five cores", 5, 4),
            Case("six cores", 6, 4),
            Case("seven cores use maximum inference threads", 7, 6),
            Case("typical eight core phone uses maximum inference threads", 8, 6),
            Case("many cores capped", 12, 6),
        )

        cases.forEach { case ->
            assertEquals(
                case.name,
                case.expectedThreads,
                CpuThreadPolicy.select(case.availableProcessors),
            )
        }
    }

    @Test
    fun selectPerformanceCoreThreads_detectsBigLittleTopologies() {
        // Snapdragon 8+ Gen 1 (4x LITTLE + 3x Big + 1x Prime) -> 4
        assertEquals(
            4,
            CpuThreadPolicy.selectPerformanceCoreThreads(
                listOf(2016000, 2016000, 2016000, 2016000, 2745600, 2745600, 2745600, 3187200),
                availableProcessors = 8,
            ),
        )
        // Snapdragon 8 Gen 2 (3x LITTLE + 4x Big + 1x Prime) -> 5
        assertEquals(
            5,
            CpuThreadPolicy.selectPerformanceCoreThreads(
                listOf(2016000, 2016000, 2016000, 2803200, 2803200, 2803200, 2803200, 3187200),
                availableProcessors = 8,
            ),
        )
        // Snapdragon 8 Gen 3 (2x LITTLE + 5x Big + 1x Prime) -> 6
        assertEquals(
            6,
            CpuThreadPolicy.selectPerformanceCoreThreads(
                listOf(2265600, 2265600, 2956800, 2956800, 3148800, 3148800, 3148800, 3302400),
                availableProcessors = 8,
            ),
        )
        // Mid-range 2+6 (6x LITTLE + 2x Big) -> 2
        assertEquals(
            2,
            CpuThreadPolicy.selectPerformanceCoreThreads(
                listOf(1800000, 1800000, 1800000, 1800000, 1800000, 1800000, 2400000, 2400000),
                availableProcessors = 8,
            ),
        )
        // All-big-core homogeneous (e.g. Dimensity 9300) -> 6
        assertEquals(
            6,
            CpuThreadPolicy.selectPerformanceCoreThreads(
                listOf(2000000, 2000000, 2000000, 2000000, 2850000, 2850000, 2850000, 3250000)
                    .map { 3000000L },
                availableProcessors = 8,
            ),
        )
        // Unreadable sysfs fallback -> 4 on 8-core device
        assertEquals(
            4,
            CpuThreadPolicy.selectPerformanceCoreThreads(emptyList(), availableProcessors = 8),
        )
    }

    @Test
    fun nativePolicy_matchesJvmThreadBuckets() {
        val source = listOf(
            File("../llama-android/src/main/cpp/llama_thread_policy.cpp"),
            File("llama-android/src/main/cpp/llama_thread_policy.cpp"),
        ).firstOrNull(File::isFile)?.readText()
            ?: error("llama_thread_policy.cpp not found")

        data class Case(
            val name: String,
            val marker: String,
        )

        listOf(
            Case("invalid core count is clamped", "std::max(1, available_processors)"),
            Case("one core selects one thread", "if (processors == 1) return 1"),
            Case("up to four cores selects two threads", "if (processors <= 4) return 2"),
            Case("up to six cores selects four threads", "if (processors <= 6) return 4"),
            Case("seven or more cores selects six threads", "return 6"),
            Case("generation thread override is explicit", "GAMEOCR_GENERATION_THREADS"),
            Case("prompt thread override is explicit", "GAMEOCR_PROMPT_THREADS"),
        ).forEach { case ->
            assertTrue(case.name, source.contains(case.marker))
        }
    }
}
