package com.gameocr.app.ocr

import android.graphics.PointF
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * DBNet 后处理纯 Kotlin 实现，对齐 PaddleOCR 官方流水线：
 *   prob_map → bin → BFS 联通域 → 边界点 → 凸包 → 最小外接旋转矩形 → box 得分复核 → unclip 外推。
 *
 * No OpenCV/pyclipper runtime dependency. Optional column separation handles weak probability
 * bridges before unclip; replacing connected components with contours alone does not split them.
 */
object DBPostprocessor {

    /**
     * 旋转矩形 4 个角，按 left-top / right-top / right-bottom / left-bottom 排（针对
     * 接近水平的文字行）。对倾斜矩形，p0->p1 方向就是文字基线方向。
     */
    data class Quad @JvmOverloads constructor(
        val p0: PointF, val p1: PointF, val p2: PointF, val p3: PointF,
        // Unexpanded detector support, distinct from the recognition crop's padding.
        val support: Quad? = null,
    ) {
        val centerX: Float get() = (p0.x + p1.x + p2.x + p3.x) / 4f
        val centerY: Float get() = (p0.y + p1.y + p2.y + p3.y) / 4f
        val width: Float get() = hypot(p1.x - p0.x, p1.y - p0.y)
        val height: Float get() = hypot(p3.x - p0.x, p3.y - p0.y)

        fun axisAlignedBounds(): IntArray {
            val xs = floatArrayOf(p0.x, p1.x, p2.x, p3.x)
            val ys = floatArrayOf(p0.y, p1.y, p2.y, p3.y)
            return intArrayOf(xs.min().toInt(), ys.min().toInt(), xs.max().toInt(), ys.max().toInt())
        }
    }

    private data class IntPoint(val x: Int, val y: Int)

    /**
     * 主入口：从 prob_map 提取所有候选 Quad（已映射到原图坐标系）。
     *
     * @param probMap DBNet 输出 [H][W] 概率图
     * @param scaleX 把 prob_map X 坐标还原到原图坐标
     * @param scaleY 把 prob_map Y 坐标还原到原图坐标
     * @param binThresh 二值化阈值
     * @param scoreThresh box 平均概率阈值（低于丢）
     * @param unclipRatio 外扩比例（pyclipper unclip 公式：dist = area * ratio / perim）
     * @param minSide 旋转矩形短边阈值（prob_map 尺度下像素）
     */
    @JvmOverloads
    fun extractQuads(
        probMap: Array<FloatArray>,
        scaleX: Float,
        scaleY: Float,
        binThresh: Float,
        scoreThresh: Float,
        unclipRatio: Float,
        minSide: Int = 3,
        retainSupport: Boolean = false,
        columnCutValidator: ((Float, Int, Int) -> Boolean)? = null,
        roiLeft: Int = 0,
        roiTop: Int = 0,
        roiRight: Int = -1,
        roiBottom: Int = -1,
    ): List<Quad> {
        val h = probMap.size
        if (h == 0) return emptyList()
        val w = probMap[0].size
        if (w == 0) return emptyList()
        val xMin = roiLeft.coerceIn(0, w)
        val yMin = roiTop.coerceIn(0, h)
        val xMax = if (roiRight < 0) w else roiRight.coerceIn(xMin, w)
        val yMax = if (roiBottom < 0) h else roiBottom.coerceIn(yMin, h)
        val visited = BooleanArray(h * w)
        val result = mutableListOf<Quad>()
        val splitIndices = mutableSetOf<Int>()

        // Reusable primitive buffers eliminate tens of thousands of boxed IntPoint / IntArray(2)
        // allocations per frame during 8-connected flood fill.
        var stack = IntArray(256)
        var compPixels = IntArray(256)
        var boundPixels = IntArray(128)

        for (y0 in yMin until yMax) {
            val row0 = probMap[y0]
            val rowBase0 = y0 * w
            for (x0 in xMin until xMax) {
                val startIdx = rowBase0 + x0
                if (visited[startIdx] || row0[x0] < binThresh) continue
                var stackTop = 0
                var compSize = 0
                var boundSize = 0
                stack[stackTop++] = startIdx
                visited[startIdx] = true
                while (stackTop > 0) {
                    val idx = stack[--stackTop]
                    val cy = idx / w
                    val cx = idx - cy * w
                    if (compSize == compPixels.size) compPixels = compPixels.copyOf(compPixels.size * 2)
                    compPixels[compSize++] = idx
                    // 该点 8-邻接里有任何超出 binThresh 的"边界（与背景接触）"点，则记入 boundary
                    var isBoundary = false
                    for (n in 0 until 8) {
                        val nx = cx + NEIGHBOR_DX[n]
                        val ny = cy + NEIGHBOR_DY[n]
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                            isBoundary = true
                            continue
                        }
                        if (probMap[ny][nx] < binThresh) {
                            isBoundary = true
                            continue
                        }
                        val nIdx = ny * w + nx
                        if (!visited[nIdx]) {
                            visited[nIdx] = true
                            if (stackTop == stack.size) stack = stack.copyOf(stack.size * 2)
                            stack[stackTop++] = nIdx
                        }
                    }
                    if (isBoundary) {
                        if (boundSize == boundPixels.size) boundPixels = boundPixels.copyOf(boundPixels.size * 2)
                        boundPixels[boundSize++] = idx
                    }
                }
                if (compSize < 16) continue
                val hullSourceCount = if (boundSize > 0) boundSize else compSize
                val hullSourceBuf = if (boundSize > 0) boundPixels else compPixels
                val hullPts = ArrayList<IntPoint>(hullSourceCount)
                for (i in 0 until hullSourceCount) {
                    val pIdx = hullSourceBuf[i]
                    val py = pIdx / w
                    hullPts.add(IntPoint(pIdx - py * w, py))
                }
                val hull = convexHullUnique(hullPts)
                if (hull.size < 3) continue
                val quad = minAreaRect(hull) ?: continue
                val side = minOf(quad.width, quad.height)
                if (side < minSide) continue
                val score = boxScore(probMap, quad)
                if (score < scoreThresh) continue
                val partition = if (columnCutValidator != null &&
                    kotlin.math.abs(quad.p1.y - quad.p0.y) < quad.width * 0.1f
                ) PaddleTextColumnSplitPolicy.split(
                    probMap, compPixels.copyOf(compSize), binThresh, columnCutValidator,
                ) else null
                val childSupports = partition?.members?.map { pixels ->
                    minAreaRect(convexHull(pixels.map { IntPoint(it % w, it / w) }))
                }?.takeIf { children -> children.all { it != null && minOf(it.width, it.height) >= minSide && boxScore(probMap, it) >= scoreThresh } }
                val supports = childSupports?.filterNotNull() ?: listOf(quad)
                supports.forEachIndexed { childIndex, support ->
                    var unclipped = unclip(support, unclipRatio)
                    if (supports.size > 1) {
                        // Splitting changes only the cross-column axis. Keep the parent's longitudinal
                        // extent: detached punctuation may lie beyond a short child's probability core.
                        val parentCrop = unclip(quad, unclipRatio)
                        val xs = listOf(unclipped.p0.x, unclipped.p1.x, unclipped.p2.x, unclipped.p3.x)
                        unclipped = Quad(
                            paddlePointF(xs.min(), parentCrop.p0.y), paddlePointF(xs.max(), parentCrop.p1.y),
                            paddlePointF(xs.max(), parentCrop.p2.y), paddlePointF(xs.min(), parentCrop.p3.y),
                        )
                        val l = partition!!.cuts.getOrNull(childIndex - 1) ?: Float.NEGATIVE_INFINITY
                        val r = partition.cuts.getOrNull(childIndex) ?: Float.POSITIVE_INFINITY
                        unclipped = clipHorizontal(unclipped, l, r)
                        splitIndices += result.size
                    }
                    val mapped = Quad(
                        paddlePointF(unclipped.p0.x * scaleX, unclipped.p0.y * scaleY),
                        paddlePointF(unclipped.p1.x * scaleX, unclipped.p1.y * scaleY),
                        paddlePointF(unclipped.p2.x * scaleX, unclipped.p2.y * scaleY),
                        paddlePointF(unclipped.p3.x * scaleX, unclipped.p3.y * scaleY),
                        support = if (retainSupport || columnCutValidator != null) Quad(
                            paddlePointF(support.p0.x * scaleX, support.p0.y * scaleY),
                            paddlePointF(support.p1.x * scaleX, support.p1.y * scaleY),
                            paddlePointF(support.p2.x * scaleX, support.p2.y * scaleY),
                            paddlePointF(support.p3.x * scaleX, support.p3.y * scaleY),
                        ) else null,
                    )
                    result.add(mapped)
                }
            }
        }
        // An outer child's padding must not reach an already separate neighbouring column.
        if (splitIndices.isEmpty()) return result
        return result.mapIndexed { index, crop ->
            if (index !in splitIndices) return@mapIndexed crop
            val core = crop.support!!
            var leftLimit = Float.NEGATIVE_INFINITY
            var rightLimit = Float.POSITIVE_INFINITY
            result.forEach { other ->
                val adjacent = other.support ?: return@forEach
                if (other === crop) return@forEach
                val overlap = minOf(core.p3.y, adjacent.p3.y) - maxOf(core.p0.y, adjacent.p0.y)
                if (overlap < minOf(core.height, adjacent.height) * 0.4f) return@forEach
                if (adjacent.p1.x < core.p0.x) leftLimit = maxOf(leftLimit, (adjacent.p1.x + core.p0.x) / 2)
                if (adjacent.p0.x > core.p1.x) rightLimit = minOf(rightLimit, (adjacent.p0.x + core.p1.x) / 2)
            }
            clipHorizontal(crop, leftLimit, rightLimit).copy(support = core)
        }
    }

    /**
     * PaddleX recognition-crop geometry: DBPostProcess rounds every corner and clamps it to
     * [0, width] x [0, height]; CropByPolys then refits `cv2.minAreaRect` on the integer corners
     * and orders them LT, RT, RB, LB. Returns null when the clamped box is degenerate.
     */
    internal fun fitRecognitionCropQuad(quad: Quad, imageWidth: Int, imageHeight: Int): Quad? {
        val corners = listOf(quad.p0, quad.p1, quad.p2, quad.p3).map { point ->
            IntPoint(
                Math.round(point.x).coerceIn(0, imageWidth),
                Math.round(point.y).coerceIn(0, imageHeight),
            )
        }
        return minAreaRect(convexHull(corners))?.copy(support = quad.support)
    }

    private fun clipHorizontal(q: Quad, left: Float, right: Float) = Quad(
        paddlePointF(q.p0.x.coerceIn(left, right), q.p0.y), paddlePointF(q.p1.x.coerceIn(left, right), q.p1.y),
        paddlePointF(q.p2.x.coerceIn(left, right), q.p2.y), paddlePointF(q.p3.x.coerceIn(left, right), q.p3.y),
    )

    /** Andrew monotone chain 凸包，返回逆时针顺序点集。 */
    private fun convexHull(pts: List<IntPoint>): List<IntPoint> {
        if (pts.size <= 2) return pts
        return convexHullUnique(pts.distinct())
    }

    private fun convexHullUnique(pts: List<IntPoint>): List<IntPoint> {
        if (pts.size <= 2) return pts
        val sorted = pts.sortedWith(compareBy({ it.x }, { it.y }))
        if (sorted.size <= 2) return sorted
        val hull = ArrayList<IntPoint>(sorted.size.coerceAtMost(64))
        // 下半
        for (p in sorted) {
            while (hull.size >= 2 && cross(hull[hull.size - 2], hull[hull.size - 1], p) <= 0) {
                hull.removeAt(hull.size - 1)
            }
            hull.add(p)
        }
        val lower = hull.size + 1
        // 上半
        for (i in sorted.size - 2 downTo 0) {
            val p = sorted[i]
            while (hull.size >= lower && cross(hull[hull.size - 2], hull[hull.size - 1], p) <= 0) {
                hull.removeAt(hull.size - 1)
            }
            hull.add(p)
        }
        hull.removeAt(hull.size - 1)
        return hull
    }

    private fun cross(o: IntPoint, a: IntPoint, b: IntPoint): Long =
        (a.x - o.x).toLong() * (b.y - o.y) - (a.y - o.y).toLong() * (b.x - o.x)

    /**
     * Rotating calipers 找最小面积外接矩形。
     * 思路：最小外接矩形必有一边与凸包某条边重合，枚举凸包每条边，按该方向投影所有点找
     * axis-aligned bbox，取面积最小的。
     */
    private fun minAreaRect(hull: List<IntPoint>): Quad? {
        if (hull.size < 3) return null
        var bestArea = Double.MAX_VALUE
        var bestQuad: Quad? = null
        val n = hull.size
        for (i in 0 until n) {
            val a = hull[i]
            val b = hull[(i + 1) % n]
            val dx = (b.x - a.x).toDouble()
            val dy = (b.y - a.y).toDouble()
            val len = sqrt(dx * dx + dy * dy)
            if (len < 1e-6) continue
            val ux = dx / len; val uy = dy / len      // 沿边方向单位向量
            val vx = -uy; val vy = ux                 // 垂直方向单位向量（逆时针 90 度）
            var minU = Double.MAX_VALUE; var maxU = -Double.MAX_VALUE
            var minV = Double.MAX_VALUE; var maxV = -Double.MAX_VALUE
            for (p in hull) {
                val px = p.x.toDouble(); val py = p.y.toDouble()
                val u = px * ux + py * uy
                val v = px * vx + py * vy
                if (u < minU) minU = u
                if (u > maxU) maxU = u
                if (v < minV) minV = v
                if (v > maxV) maxV = v
            }
            val w = maxU - minU; val h = maxV - minV
            val area = w * h
            if (area < bestArea && w > 1 && h > 1) {
                bestArea = area
                fun toXY(u: Double, v: Double) = paddlePointF(
                    (u * ux + v * vx).toFloat(),
                    (u * uy + v * vy).toFloat()
                )
                val c00 = toXY(minU, minV)
                val c10 = toXY(maxU, minV)
                val c11 = toXY(maxU, maxV)
                val c01 = toXY(minU, maxV)
                // 按 left-top / right-top / right-bottom / left-bottom 排序，规则同 PaddleOCR 官方
                bestQuad = sortCornersLikePaddle(c00, c10, c11, c01)
            }
        }
        return bestQuad
    }

    /**
     * PaddleOCR 官方的 4 角排序方法：先按 x 升序排，取前 2 为左、后 2 为右；
     * 左中按 y 升序得到 LT/LB，右中按 y 升序得到 RT/RB。最终顺序：LT, RT, RB, LB。
     */
    private fun sortCornersLikePaddle(a: PointF, b: PointF, c: PointF, d: PointF): Quad {
        val sorted = listOf(a, b, c, d).sortedBy { it.x }
        val leftPair = sorted.take(2).sortedBy { it.y }
        val rightPair = sorted.drop(2).sortedBy { it.y }
        return Quad(leftPair[0], rightPair[0], rightPair[1], leftPair[1])
    }

    /** prob_map 内 quad 多边形内的像素平均概率（按行求交点区间，避免逐像素射线法）。 */
    private fun boxScore(probMap: Array<FloatArray>, quad: Quad): Float {
        val bounds = quad.axisAlignedBounds()
        val h = probMap.size; val w = probMap[0].size
        val x0 = bounds[0].coerceAtLeast(0)
        val y0 = bounds[1].coerceAtLeast(0)
        val x1 = bounds[2].coerceAtMost(w - 1)
        val y1 = bounds[3].coerceAtMost(h - 1)
        if (x1 <= x0 || y1 <= y0) return 0f
        val px0 = quad.p0.x; val py0 = quad.p0.y
        val px1 = quad.p1.x; val py1 = quad.p1.y
        val px2 = quad.p2.x; val py2 = quad.p2.y
        val px3 = quad.p3.x; val py3 = quad.p3.y
        val xs = FloatArray(4)
        var sum = 0.0
        var count = 0
        for (y in y0..y1) {
            val py = y.toFloat() + 0.5f
            var crossCount = 0
            if ((py0 > py) != (py3 > py)) xs[crossCount++] = (px3 - px0) * (py - py0) / (py3 - py0 + 1e-9f) + px0
            if ((py1 > py) != (py0 > py)) xs[crossCount++] = (px0 - px1) * (py - py1) / (py0 - py1 + 1e-9f) + px1
            if ((py2 > py) != (py1 > py)) xs[crossCount++] = (px1 - px2) * (py - py2) / (py1 - py2 + 1e-9f) + px2
            if ((py3 > py) != (py2 > py)) xs[crossCount++] = (px2 - px3) * (py - py3) / (py2 - py3 + 1e-9f) + px3
            if (crossCount < 2) continue
            // Sort up to 4 crossings (convex quad almost always has 2).
            for (i in 1 until crossCount) {
                val key = xs[i]
                var j = i - 1
                while (j >= 0 && xs[j] > key) {
                    xs[j + 1] = xs[j]
                    j--
                }
                xs[j + 1] = key
            }
            val row = probMap[y]
            var k = 0
            while (k + 1 < crossCount) {
                // Match original strict inequality `x + 0.5f < cross`:
                // inside between xs[k] <= x + 0.5f < xs[k + 1].
                val startX = kotlin.math.ceil((xs[k] - 0.5f).toDouble()).toInt().coerceAtLeast(x0)
                val endExcl = kotlin.math.ceil((xs[k + 1] - 0.5f).toDouble()).toInt().coerceAtMost(x1 + 1)
                for (x in startX until endExcl) {
                    sum += row[x]
                    count++
                }
                k += 2
            }
        }
        return if (count == 0) 0f else (sum / count).toFloat()
    }

    /**
     * 旋转矩形向外扩展：dist = area * ratio / perim，与官方 pyclipper JT_ROUND 偏移后再取
     * get_mini_boxes 的结果等价（圆角偏移的最小外接矩形即各边外推 dist）。官方没有上限。
     * 实现：沿矩形 u (=p0p1) / v (=p0p3) 方向各扩展 dist。
     */
    internal fun unclip(quad: Quad, ratio: Float): Quad {
        val w = quad.width
        val h = quad.height
        if (w <= 1f || h <= 1f) return quad
        val area = w * h
        val perim = 2 * (w + h)
        val dist = area * ratio / perim
        // u 方向（沿 p0->p1）
        val ux = (quad.p1.x - quad.p0.x) / w
        val uy = (quad.p1.y - quad.p0.y) / w
        // v 方向（沿 p0->p3）
        val vx = (quad.p3.x - quad.p0.x) / h
        val vy = (quad.p3.y - quad.p0.y) / h
        fun shift(p: PointF, du: Float, dv: Float) = paddlePointF(
            p.x + du * ux + dv * vx,
            p.y + du * uy + dv * vy
        )
        return Quad(
            shift(quad.p0, -dist, -dist),
            shift(quad.p1, dist, -dist),
            shift(quad.p2, dist, dist),
            shift(quad.p3, -dist, dist)
        )
    }

    private val NEIGHBOR_DX = intArrayOf(-1, 0, 1, -1, 1, -1, 0, 1)
    private val NEIGHBOR_DY = intArrayOf(-1, -1, -1, 0, 0, 1, 1, 1)
}
