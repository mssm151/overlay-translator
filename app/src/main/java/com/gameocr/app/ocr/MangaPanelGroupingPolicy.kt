package com.gameocr.app.ocr

import com.gameocr.app.ocr.BubbleClusterer.IntRect

/** Keep existing OCR members, but never send text on opposite sides of a frame to one crop. */
internal object MangaPanelGroupingPolicy {
    data class Separator(val vertical: Boolean, val lane: Int, val start: Int, val end: Int)
    data class Result(
        val entries: List<MangaOcrBubbleGroupingPolicy.Entry>,
        val originalIndices: List<Int>,
        val splitOriginalIndices: Set<Int>,
        val memberBounds: List<IntRect>,
    )

    fun separators(width: Int, height: Int, argb: IntArray): List<Separator> {
        require(width > 0 && height > 0 && argb.size == width * height)
        val minimumRun = maxOf(24, minOf(width, height) / 10)
        val edgeRadius = maxOf(2, minOf(width, height) / 150)
        val output = mutableListOf<Separator>()
        val size = argb.size
        val luminances = ByteArray(size)
        var idx = 0
        while (idx < size) {
            val c = argb[idx]
            luminances[idx] = (((c ushr 16 and 255) * 299 +
                (c ushr 8 and 255) * 587 + (c and 255) * 114) / 1000).toByte()
            idx++
        }
        scanVerticalSeparators(width, height, luminances, edgeRadius, minimumRun, output)
        scanHorizontalSeparators(width, height, luminances, edgeRadius, minimumRun, output)
        val merged = mutableListOf<Separator>()
        output.sortedWith(compareBy({ it.vertical }, { it.lane }, { it.start })).forEach { line ->
            val previous = merged.lastOrNull()
            if (previous != null && previous.vertical == line.vertical &&
                line.lane - previous.lane <= edgeRadius && line.start <= previous.end && line.end >= previous.start) {
                merged[merged.lastIndex] = previous.copy(start = minOf(previous.start, line.start), end = maxOf(previous.end, line.end))
            } else merged += line
        }
        return merged
    }

    /**
     * Single row-major pass for vertical separators (lanes = columns `1 until width - 1`),
     * maintaining per-column active dark runs with zero full-frame flags allocation or column striding.
     */
    private fun scanVerticalSeparators(
        width: Int,
        height: Int,
        luminances: ByteArray,
        radius: Int,
        minimumRun: Int,
        output: MutableList<Separator>,
    ) {
        if (width < 3) return
        val runStart = IntArray(width) { -1 }
        val runLightBefore = IntArray(width)
        val runLightAfter = IntArray(width)
        val lastLane = width - 1
        for (y in 0 until height) {
            val base = y * width
            var before = if ((luminances[base].toInt() and 255) >= 225) 1 else 0
            var after = 0
            val initEnd = minOf(lastLane, 1 + radius)
            var n = 2
            while (n <= initEnd) {
                if ((luminances[base + n].toInt() and 255) >= 225) after++
                n++
            }
            var x = 1
            while (x < lastLane) {
                val p = base + x
                val lPrev = luminances[p - 1].toInt() and 255
                val lCurr = luminances[p].toInt() and 255
                val lNext = luminances[p + 1].toInt() and 255
                if (lPrev < 110 || lCurr < 110 || lNext < 110) {
                    if (runStart[x] < 0) {
                        runStart[x] = y
                        runLightBefore[x] = 0
                        runLightAfter[x] = 0
                    }
                    if (before > 0) runLightBefore[x]++
                    if (after > 0) runLightAfter[x]++
                } else {
                    val start = runStart[x]
                    if (start >= 0) {
                        val run = y - start
                        if (run >= minimumRun && maxOf(runLightBefore[x], runLightAfter[x]) >= run * 0.80f) {
                            output += Separator(true, x, start, y)
                        }
                        runStart[x] = -1
                    }
                }
                if (lCurr >= 225) before++
                val removed = x - radius
                if (removed >= 0 && (luminances[base + removed].toInt() and 255) >= 225) before--
                if (lNext >= 225) after--
                val added = x + radius + 1
                if (added < width && (luminances[base + added].toInt() and 255) >= 225) after++
                x++
            }
        }
        var x = 1
        while (x < lastLane) {
            val start = runStart[x]
            if (start >= 0) {
                val run = height - start
                if (run >= minimumRun && maxOf(runLightBefore[x], runLightAfter[x]) >= run * 0.80f) {
                    output += Separator(true, x, start, height)
                }
            }
            x++
        }
    }

    /**
     * Single row-major pass for horizontal separators (lanes = rows `1 until height - 1`),
     * using rolling per-column bright counts so all luminance reads stay strictly sequential.
     */
    private fun scanHorizontalSeparators(
        width: Int,
        height: Int,
        luminances: ByteArray,
        radius: Int,
        minimumRun: Int,
        output: MutableList<Separator>,
    ) {
        if (height < 3) return
        val beforeCount = IntArray(width)
        val afterCount = IntArray(width)
        var x = 0
        while (x < width) {
            if ((luminances[x].toInt() and 255) >= 225) beforeCount[x] = 1
            x++
        }
        val initEndY = minOf(height - 1, 1 + radius)
        for (ny in 2..initEndY) {
            val rowBase = ny * width
            x = 0
            while (x < width) {
                if ((luminances[rowBase + x].toInt() and 255) >= 225) afterCount[x]++
                x++
            }
        }
        val lastRow = height - 1
        for (y in 1 until lastRow) {
            val prevBase = (y - 1) * width
            val currBase = y * width
            val nextBase = (y + 1) * width
            val removedY = y - radius
            val removedBase = if (removedY >= 0) removedY * width else -1
            val addedY = y + radius + 1
            val addedBase = if (addedY < height) addedY * width else -1

            var runStart = -1
            var lightBefore = 0
            var lightAfter = 0
            x = 0
            while (x < width) {
                val lPrev = luminances[prevBase + x].toInt() and 255
                val lCurr = luminances[currBase + x].toInt() and 255
                val lNext = luminances[nextBase + x].toInt() and 255
                if (lPrev < 110 || lCurr < 110 || lNext < 110) {
                    if (runStart < 0) {
                        runStart = x
                        lightBefore = 0
                        lightAfter = 0
                    }
                    if (beforeCount[x] > 0) lightBefore++
                    if (afterCount[x] > 0) lightAfter++
                } else if (runStart >= 0) {
                    val run = x - runStart
                    if (run >= minimumRun && maxOf(lightBefore, lightAfter) >= run * 0.80f) {
                        output += Separator(false, y, runStart, x)
                    }
                    runStart = -1
                }
                if (lCurr >= 225) beforeCount[x]++
                if (removedBase >= 0 && (luminances[removedBase + x].toInt() and 255) >= 225) beforeCount[x]--
                if (lNext >= 225) afterCount[x]--
                if (addedBase >= 0 && (luminances[addedBase + x].toInt() and 255) >= 225) afterCount[x]++
                x++
            }
            if (runStart >= 0) {
                val run = width - runStart
                if (run >= minimumRun && maxOf(lightBefore, lightAfter) >= run * 0.80f) {
                    output += Separator(false, y, runStart, width)
                }
            }
        }
    }

    fun split(
        entries: List<MangaOcrBubbleGroupingPolicy.Entry>,
        members: List<IntRect>,
        separators: List<Separator>,
    ): Result {
        val output = mutableListOf<MangaOcrBubbleGroupingPolicy.Entry>()
        val origins = mutableListOf<Int>()
        val split = linkedSetOf<Int>()
        val clippedMembers = members.toMutableList()
        entries.forEachIndexed { entryIndex, entry ->
            val indices = entry.bubble.memberIndices
            val parents = IntArray(indices.size) { it }
            fun root(value: Int): Int {
                var current = value
                while (parents[current] != current) { parents[current] = parents[parents[current]]; current = parents[current] }
                return current
            }
            for (a in indices.indices) for (b in a + 1 until indices.size) {
                if (separators.none { separates(it, members[indices[a]], members[indices[b]]) }) {
                    parents[root(b)] = root(a)
                }
            }
            val groups = indices.indices.groupBy(::root).values
            if (groups.size <= 1) {
                output += entry; origins += entryIndex
            } else {
                split += entryIndex
                groups.forEach { group ->
                    val kept = group.map(indices::get)
                    val boxes = kept.map(members::get)
                    var bounds = IntRect(boxes.minOf { it.left }, boxes.minOf { it.top },
                        boxes.maxOf { it.right }, boxes.maxOf { it.bottom })
                    separators.filter { line -> indices.any { a -> indices.any { b ->
                        separates(line, members[a], members[b])
                    } } }.forEach { line ->
                        val centers = boxes.map { if (line.vertical) (it.left + it.right) / 2 else (it.top + it.bottom) / 2 }
                        bounds = when {
                            line.vertical && centers.all { it < line.lane } -> bounds.copy(right = minOf(bounds.right, line.lane))
                            line.vertical && centers.all { it > line.lane } -> bounds.copy(left = maxOf(bounds.left, line.lane + 1))
                            !line.vertical && centers.all { it < line.lane } -> bounds.copy(bottom = minOf(bounds.bottom, line.lane))
                            !line.vertical && centers.all { it > line.lane } -> bounds.copy(top = maxOf(bounds.top, line.lane + 1))
                            else -> bounds
                        }
                    }
                    kept.forEach { member ->
                        val box = members[member]
                        clippedMembers[member] = IntRect(maxOf(box.left, bounds.left), maxOf(box.top, bounds.top),
                            minOf(box.right, bounds.right), minOf(box.bottom, bounds.bottom))
                    }
                    // The recognition padding/evidence rectangle may itself cross the frame.
                    output += entry.copy(bubble = entry.bubble.copy(rect = bounds,
                        contentRect = bounds, memberIndices = kept))
                    origins += entryIndex
                }
            }
        }
        return Result(output, origins, split, clippedMembers)
    }

    private fun separates(line: Separator, first: IntRect, second: IntRect): Boolean {
        val a = if (line.vertical) (first.left + first.right) / 2 else (first.top + first.bottom) / 2
        val b = if (line.vertical) (second.left + second.right) / 2 else (second.top + second.bottom) / 2
        if (line.lane !in minOf(a, b) + 1 until maxOf(a, b)) return false
        // Ruby and short words need not overlap along the frame. Using only their overlap
        // allows them to bridge two panels transitively through the grouping graph.
        val firstAlong = if (line.vertical) (first.top + first.bottom) / 2 else (first.left + first.right) / 2
        val secondAlong = if (line.vertical) (second.top + second.bottom) / 2 else (second.left + second.right) / 2
        val start = minOf(firstAlong, secondAlong)
        val end = maxOf(firstAlong, secondAlong) + 1
        val thickness = if (line.vertical) minOf(first.width, second.width) else minOf(first.height, second.height)
        val overlap = minOf(end, line.end) - maxOf(start, line.start)
        return overlap >= (end - start) * 0.80f && line.end - line.start >= thickness * 3
    }
}
