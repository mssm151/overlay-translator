package com.gameocr.app.ocr

import org.junit.Assert.assertEquals
import org.junit.Test

class LiteRtOcrSizingTest {

    @Test
    fun recognitionSize_selectsBucketFromAspectRatio() {
        data class Case(
            val width: Int,
            val height: Int,
            val expectedBucket: Int,
            val expectedContentWidth: Int,
        )

        listOf(
            // 48 高时宽度直接等于 48 * w / h，向上取整。
            Case(width = 300, height = 48, expectedBucket = 320, expectedContentWidth = 300),
            Case(width = 320, height = 48, expectedBucket = 320, expectedContentWidth = 320),
            Case(width = 321, height = 48, expectedBucket = 640, expectedContentWidth = 321),
            Case(width = 500, height = 48, expectedBucket = 640, expectedContentWidth = 500),
            Case(width = 640, height = 48, expectedBucket = 640, expectedContentWidth = 640),
            Case(width = 641, height = 48, expectedBucket = 960, expectedContentWidth = 641),
            Case(width = 900, height = 48, expectedBucket = 960, expectedContentWidth = 900),
            // 超宽行压缩到 960。
            Case(width = 3000, height = 48, expectedBucket = 960, expectedContentWidth = 960),
            // 比 48 矮的裁剪：内容宽度很小，但仍放进最小桶。
            Case(width = 10, height = 48, expectedBucket = 320, expectedContentWidth = 10),
        ).forEach { case ->
            val actual = LiteRtOcrSizing.recognitionSize(case.width, case.height)
            assertEquals(
                "${case.width}x${case.height} bucket",
                case.expectedBucket,
                actual.bucketWidth,
            )
            assertEquals(
                "${case.width}x${case.height} content",
                case.expectedContentWidth,
                actual.contentWidth,
            )
        }
    }

    @Test
    fun recognitionSize_ceilRoundsUpTwoPixelRatio() {
        // 48 * 100 / 47 = 102.13 → 向上取整 103，而不是截断的 102。
        val actual = LiteRtOcrSizing.recognitionSize(width = 100, height = 47)
        assertEquals(320, actual.bucketWidth)
        assertEquals(103, actual.contentWidth)
    }

    @Test(expected = IllegalArgumentException::class)
    fun recognitionSize_rejectsZeroHeight() {
        LiteRtOcrSizing.recognitionSize(width = 100, height = 0)
    }

    @Test
    fun recognitionSize_supportsManga992Bucket() {
        val buckets = LiteRtOcrSizing.MANGA_REC_BUCKETS
        val mid = LiteRtOcrSizing.recognitionSize(width = 700, height = 48, buckets = buckets)
        assertEquals(992, mid.bucketWidth)
        assertEquals(700, mid.contentWidth)

        val capped = LiteRtOcrSizing.recognitionSize(width = 1500, height = 48, buckets = buckets)
        assertEquals(992, capped.bucketWidth)
        assertEquals(992, capped.contentWidth)
    }
}
