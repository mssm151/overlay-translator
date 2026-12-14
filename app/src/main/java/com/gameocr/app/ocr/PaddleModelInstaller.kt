package com.gameocr.app.ocr

import android.content.Context
import com.gameocr.app.R
import com.gameocr.app.data.LlmMirrorChoice
import com.gameocr.app.data.PaddleModelVersion
import com.gameocr.app.data.PaddleOcrAccelerator
import com.gameocr.app.data.SettingsRepository
import com.gameocr.app.download.ModelFileDownloader
import com.gameocr.app.download.ModelDownloadWorkPolicy
import dagger.hilt.android.qualifiers.ApplicationContext
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.channels.SendChannel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.flowOn
import timber.log.Timber
import java.io.File
import java.io.FileOutputStream

/**
 * PaddleOCR PP-OCRv5 mobile 模型安装器。
 *
 * 三个文件 ([FILE_DET]/[FILE_REC]/[FILE_KEYS_YAML]) 按下载源列表依次尝试：
 * - 1. 用户在 settings 自定义的镜像 URL（如果填了）
 * - 2. PaddlePaddle 官方 Hugging Face 仓库及其 hf-mirror 镜像
 *
 * 每个文件独立 fallback，第一个 HTTP 200 的源就用。所有源都挂才报错。
 *
 * 这样用户开箱即用，不需要手动填 URL；只有所有公开源都挂掉时才需要自架镜像。
 */
@Singleton
class PaddleModelInstaller @Inject constructor(
    @ApplicationContext private val context: Context,
    private val downloader: ModelFileDownloader,
    private val settingsRepository: SettingsRepository
) {

    val modelsDir: File by lazy { File(context.filesDir, "models/paddle").apply { mkdirs() } }

    /** 每个版本使用独立子目录；v5 迁入子目录以避免继续复用旧社区模型。 */
    private fun dirFor(version: PaddleModelVersion): File =
        File(modelsDir, modelDirectoryName(version)).apply { mkdirs() }

    data class InstalledFiles(val det: File, val rec: File, val keys: File) {
        val allReady: Boolean get() = det.exists() && rec.exists() && keys.exists()
        val totalBytes: Long get() = det.length() + rec.length() + keys.length()
    }

    /**
     * PP-OCRv6 small 的 LiteRT 模型文件。GPU 推理只使用这一套；识别模型按输入宽度分桶，
     * 与 LiteRT 固定 shape 的要求对应。
     */
    data class LiteRtFiles(
        val det: File,
        val rec: Map<Int, File>,
        val charset: File,
    ) {
        val allReady: Boolean
            get() = det.exists() && rec.values.all { it.exists() } && charset.exists()
        val totalBytes: Long
            get() = det.length() + rec.values.sumOf { it.length() } + charset.length()
    }

    fun checkInstalled(): InstalledFiles? =
        PaddleModelVersion.entries.firstNotNullOfOrNull { version -> checkInstalled(version) }

    fun checkInstalled(version: PaddleModelVersion): InstalledFiles? {
        val dir = dirFor(version)
        val det = File(dir, FILE_DET)
        val rec = File(dir, FILE_REC)
        val keys = File(dir, PaddleModelInstaller.keysFileName(version))
        val files = InstalledFiles(det, rec, keys)
        return files.takeIf { it.allReady }
    }

    private val bundledMangaLiteRtLock = Any()
    @Volatile private var bundledMangaLiteRtUnpacked = false

    private fun ensureBundledMangaLiteRtAssets(dir: File) {
        if (bundledMangaLiteRtUnpacked) return
        synchronized(bundledMangaLiteRtLock) {
            if (bundledMangaLiteRtUnpacked) return
            val names = buildList {
                add(LITERT_FILE_DET)
                LITERT_MANGA_REC_BUCKETS.forEach { add(litertRecFileName(it)) }
                add(LITERT_FILE_CHARSET)
            }
            for (name in names) {
                val dest = File(dir, name)
                if (dest.isFile && dest.length() > 0L) continue
                val tmp = File(dir, "$name.asset.tmp")
                runCatching {
                    context.assets.open("models/paddle/v6manga/$name").use { input ->
                        FileOutputStream(tmp).use { output -> input.copyTo(output) }
                    }
                    if (tmp.length() > 0L) {
                        if (dest.exists()) dest.delete()
                        tmp.renameTo(dest)
                    } else {
                        tmp.delete()
                    }
                }.onFailure {
                    tmp.delete()
                }
            }
            bundledMangaLiteRtUnpacked = true
        }
    }

    /** PP-OCRv6 small 与 V6_MANGA 支持配套的 LiteRT 模型；其他版本返回 null。 */
    fun checkLiteRtInstalled(version: PaddleModelVersion): LiteRtFiles? {
        if (!supportsLiteRt(version)) return null
        val dir = dirFor(version)
        if (version == PaddleModelVersion.V6_MANGA) {
            ensureBundledMangaLiteRtAssets(dir)
        }
        val files = LiteRtFiles(
            det = File(dir, LITERT_FILE_DET),
            rec = litertRecBuckets(version).associateWith { File(dir, litertRecFileName(it)) },
            charset = File(dir, LITERT_FILE_CHARSET),
        )
        return files.takeIf { it.allReady }
    }

    data class Progress(
        val file: String,
        val mirror: String,
        val downloaded: Long,
        val total: Long,
        val done: Boolean,
        val error: String? = null
    )

    internal suspend fun downloadProbeUrl(version: PaddleModelVersion): String {
        val settings = settingsRepository.get()
        val legacyMirror = settings.paddleModelMirrorUrl.trim().takeIf { it.isNotBlank() }
        val networkMirror = settings.localLlmMirrorUrl
            .trim()
            .takeIf { settings.localLlmMirror == LlmMirrorChoice.CUSTOM && it.isNotBlank() }
        val defaults = defaultModelUrls(version).det
        return urlsFor(
            userMirror = legacyMirror ?: networkMirror,
            file = FILE_DET,
            defaults = defaults,
            choice = settings.localLlmMirror,
        ).first()
    }

    fun downloadAll(): Flow<Progress> = downloadAll(PaddleModelVersion.V5_MOBILE)

    fun downloadAll(version: PaddleModelVersion): Flow<Progress> = channelFlow {
        val settings = settingsRepository.get()
        val legacyMirror = settings.paddleModelMirrorUrl.trim().takeIf { it.isNotBlank() }
        val networkMirror = settings.localLlmMirrorUrl
            .trim()
            .takeIf { settings.localLlmMirror == LlmMirrorChoice.CUSTOM && it.isNotBlank() }
        val userMirror = legacyMirror ?: networkMirror
        val dir = dirFor(version)

        val modelUrls = PaddleModelInstaller.defaultModelUrls(version)
        val keysFile = PaddleModelInstaller.keysFileName(version)

        val plans: List<Triple<String, File, List<String>>> = buildList {
            add(Triple(FILE_DET, File(dir, FILE_DET), urlsFor(userMirror, FILE_DET, modelUrls.det, settings.localLlmMirror)))
            add(Triple(FILE_REC, File(dir, FILE_REC), urlsFor(userMirror, FILE_REC, modelUrls.rec, settings.localLlmMirror)))
            add(Triple(keysFile, File(dir, keysFile), urlsFor(userMirror, keysFile, modelUrls.keys, settings.localLlmMirror)))
            // GPU 是用户显式选择的能力：只有 CPU 路径时不必多下 ~77MB 的 LiteRT 模型。
            if (version == PaddleModelVersion.V6_SMALL &&
                settings.paddleOcrAccelerator == PaddleOcrAccelerator.GPU
            ) {
                addAll(litertDownloadPlans(dir, settings.localLlmMirror))
            }
        }

        for ((name, dest, urls) in plans) {
            if (dest.exists() && dest.length() > 0) {
                send(Progress(name, "(already installed)", dest.length(), dest.length(), true))
                continue
            }
            var ok = false
            var lastErr: Exception? = null
            for (url in urls) {
                val mirror = url.substringAfter("//").substringBefore("/")
                try {
                    downloadOne(url, dest, channel, name, mirror)
                    ok = true
                    send(Progress(name, mirror, dest.length(), dest.length(), true))
                    break
                } catch (t: Exception) {
                    if (t is CancellationException) throw t
                    lastErr = t
                    if (!ModelDownloadWorkPolicy.mayTryAnotherSource(t)) throw t
                    Timber.w(t, "镜像失败: $url")
                }
            }
            if (!ok) throw lastErr ?: IllegalArgumentException("Model download source is empty")
        }
        if (version == PaddleModelVersion.V5_MOBILE) deleteLegacyV5Files()
    }.flowOn(Dispatchers.IO)

    private suspend fun downloadOne(
        url: String,
        dest: File,
        channel: SendChannel<Progress>,
        name: String,
        mirror: String,
    ) {
        downloader.download(url, dest, { validateDownloadedFile(name, it) }) { downloaded, total ->
            channel.trySend(Progress(name, mirror, downloaded, total, false))
        }
    }

    fun deleteAll() {
        modelsDir.mkdirs()
        modelsDir.listFiles()?.forEach { file ->
            if (file.isDirectory) file.deleteRecursively() else file.delete()
        }
    }

    private fun deleteLegacyV5Files() {
        listOf(FILE_DET, FILE_REC, LEGACY_FILE_KEYS).forEach { name ->
            File(modelsDir, name).delete()
            File(modelsDir, "$name.tmp").delete()
        }
    }

    /**
     * 从用户选的本地文件 Uri 导入模型。按文件名自动识别：
     * - 名字含 `det` + 扩展名 .onnx → 检测模型
     * - 名字含 `rec` + 扩展名 .onnx → 识别模型
     * - 所有版本的 .yml/.yaml → keys.yml（官方 inference.yml 内嵌 character_dict）
     *
     * 识别不出来就跳过。返回已成功导入的文件数。
     */
    suspend fun importFromLocal(
        uris: List<android.net.Uri>,
        version: PaddleModelVersion = PaddleModelVersion.V5_MOBILE,
    ): Int = kotlinx.coroutines.withContext(Dispatchers.IO) {
        val dir = dirFor(version)
        var imported = 0
        for (uri in uris) {
            val name = queryDisplayName(uri) ?: continue
            val target = localImportTargetFileName(name, version) ?: continue
            try {
                context.contentResolver.openInputStream(uri)?.use { input ->
                    FileOutputStream(File(dir, target)).use { output ->
                        input.copyTo(output)
                    }
                }
                imported++
                Timber.i("Imported $name → $target")
            } catch (t: Throwable) {
                Timber.w(t, "Import failed: $name")
            }
        }
        if (version == PaddleModelVersion.V5_MOBILE && checkInstalled(version) != null) {
            deleteLegacyV5Files()
        }
        imported
    }

    private fun queryDisplayName(uri: android.net.Uri): String? = runCatching {
        context.contentResolver.query(uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }.getOrNull()

    companion object {
        internal fun validateDownloadedFile(name: String, file: File): String? {
            if (!file.isFile || file.length() == 0L) return "empty model file"
            val header = ByteArray(256)
            val count = file.inputStream().use { it.read(header) }
            val text = String(header, 0, count.coerceAtLeast(0), Charsets.UTF_8).trimStart().lowercase()
            return when {
                text.startsWith("<!doctype") || text.startsWith("<html") ||
                    text.startsWith("<?xml") || text.startsWith("version https://git-lfs") ||
                    (name.endsWith(".onnx") && text.startsWith("{")) -> "looks like error response"
                // A real PP-OCRv6 TFLite file is > 1MB; a few hundred bytes means an error page.
                name.endsWith(".tflite") && file.length() < 1_000_000L -> "model file too small"
                name.endsWith(".json") && !text.startsWith("[") -> "looks like error response"
                else -> null
            }
        }

        const val FILE_DET = "det.onnx"
        const val FILE_REC = "rec.onnx"
        /** PaddleOCR 官方字典内嵌在 inference.yml，下载后统一保存为 keys.yml。 */
        const val FILE_KEYS_YAML = "keys.yml"
        /** PP-OCRv6 manga 微调仓库提供的是纯文本字典（每行一个字符，19053 行）。 */
        const val FILE_KEYS_TXT = "keys.txt"
        private const val LEGACY_FILE_KEYS = "keys.txt"

        const val LITERT_FILE_DET = "litert_det.tflite"
        const val LITERT_FILE_CHARSET = "litert_characters.json"
        internal val LITERT_REC_BUCKETS = listOf(320, 640, 960)
        internal val LITERT_MANGA_REC_BUCKETS = listOf(320, 640, 992)
        internal fun litertRecFileName(width: Int): String = "litert_rec_$width.tflite"

        internal fun supportsLiteRt(version: PaddleModelVersion): Boolean =
            version == PaddleModelVersion.V6_SMALL || version == PaddleModelVersion.V6_MANGA

        internal fun litertRecBuckets(version: PaddleModelVersion): List<Int> =
            if (version == PaddleModelVersion.V6_MANGA) LITERT_MANGA_REC_BUCKETS else LITERT_REC_BUCKETS

        /** LiteRT Community 的 PP-OCRv6 small 模型（det 640 / rec 320,640,960 / 字典）。 */
        private const val LITERT_REPO = "litert-community/PP-OCRv6-Small-LiteRT"
        private fun litertUrls(file: String): List<String> = listOf(
            "https://huggingface.co/$LITERT_REPO/resolve/main/$file",
            "https://hf-mirror.com/$LITERT_REPO/resolve/main/$file",
        )

        internal fun litertDownloadPlans(
            dir: File,
            choice: LlmMirrorChoice,
        ): List<Triple<String, File, List<String>>> = buildList {
            add(
                Triple(
                    LITERT_FILE_DET,
                    File(dir, LITERT_FILE_DET),
                    orderedDefaults(litertUrls("ppocrv6_small_det_640_fp32.tflite"), choice),
                )
            )
            LITERT_REC_BUCKETS.forEach { bucket ->
                val name = litertRecFileName(bucket)
                add(
                    Triple(
                        name,
                        File(dir, name),
                        orderedDefaults(litertUrls("ppocrv6_small_rec_${bucket}_fp32.tflite"), choice),
                    )
                )
            }
            add(
                Triple(
                    LITERT_FILE_CHARSET,
                    File(dir, LITERT_FILE_CHARSET),
                    orderedDefaults(litertUrls("characters.json"), choice),
                )
            )
        }

        internal fun localImportTargetFileName(displayName: String, version: PaddleModelVersion): String? {
            val lower = displayName.lowercase()
            return when {
                lower.endsWith(".onnx") && "det" in lower -> FILE_DET
                lower.endsWith(".onnx") && "rec" in lower -> FILE_REC
                lower.endsWith(".yml") || lower.endsWith(".yaml") -> FILE_KEYS_YAML
                version == PaddleModelVersion.V6_MANGA && lower.endsWith(".txt") &&
                    ("dict" in lower || lower == FILE_KEYS_TXT) -> FILE_KEYS_TXT
                supportsLiteRt(version) && lower.endsWith("characters.json") ->
                    LITERT_FILE_CHARSET
                supportsLiteRt(version) && lower.endsWith(".tflite") && "det" in lower ->
                    LITERT_FILE_DET
                supportsLiteRt(version) && lower.endsWith(".tflite") && "rec" in lower ->
                    litertRecBuckets(version).firstNotNullOfOrNull { bucket ->
                        litertRecFileName(bucket).takeIf { lower.contains("rec_$bucket") }
                    }
                else -> null
            }
        }

        /**
         * PaddlePaddle 官方 PP-OCRv5 mobile ONNX 下载源，固定到已验证的仓库提交：
         * - det: PaddlePaddle/PP-OCRv5_mobile_det_onnx
         * - rec + keys: PaddlePaddle/PP-OCRv5_mobile_rec_onnx
         */
        private const val V5_DET_REVISION = "e6f4fa85f00e168c862bc462aebca69eef9b3d3d"
        private const val V5_REC_REVISION = "ed152b8b495f84de93cda5709d768548a9127622"
        private val DEFAULT_DET_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/$V5_DET_REVISION/inference.onnx",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/$V5_DET_REVISION/inference.onnx"
        )
        private val DEFAULT_REC_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx/resolve/$V5_REC_REVISION/inference.onnx",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv5_mobile_rec_onnx/resolve/$V5_REC_REVISION/inference.onnx"
        )
        private val DEFAULT_KEYS_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx/resolve/$V5_REC_REVISION/inference.yml",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv5_mobile_rec_onnx/resolve/$V5_REC_REVISION/inference.yml"
        )

        /** Official Korean PP-OCRv5 recognition model, pinned to a verified repository revision. */
        private const val V5_KOREAN_REC_REVISION = "5c6f574b8e2230adf4287b33e736d71b9fabd28e"
        private val V5_KOREAN_REC_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx/resolve/$V5_KOREAN_REC_REVISION/inference.onnx",
            "https://hf-mirror.com/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx/resolve/$V5_KOREAN_REC_REVISION/inference.onnx"
        )
        private val V5_KOREAN_YML_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx/resolve/$V5_KOREAN_REC_REVISION/inference.yml",
            "https://hf-mirror.com/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx/resolve/$V5_KOREAN_REC_REVISION/inference.yml"
        )

        /** Official East Slavic PP-OCRv5 recognizer and its matching dictionary. */
        private const val V5_ESLAV_REC_REVISION = "9a32171fc5718746875e1a261818884517975013"
        private val V5_ESLAV_REC_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx/resolve/$V5_ESLAV_REC_REVISION/inference.onnx",
            "https://hf-mirror.com/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx/resolve/$V5_ESLAV_REC_REVISION/inference.onnx"
        )
        private val V5_ESLAV_YML_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx/resolve/$V5_ESLAV_REC_REVISION/inference.yml",
            "https://hf-mirror.com/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx/resolve/$V5_ESLAV_REC_REVISION/inference.yml"
        )

        /**
         * PP-OCRv6 tiny ONNX 模型下载源（PaddlePaddle 官方 HuggingFace 仓库）。
         * - det: PaddlePaddle/PP-OCRv6_tiny_det_onnx (inference.onnx → 重命名为 det.onnx)
         * - rec: PaddlePaddle/PP-OCRv6_tiny_rec_onnx (inference.onnx → 重命名为 rec.onnx)
         * - keys: PP-OCRv6 rec inference.yml（内嵌 character_dict，保存为 keys.yml）
         *
         * v6 tiny 用 PPLCNetV4 backbone + CTC+NRTR 多头解码器，比 v5 mobile 更轻量、更快。
         */
        private val V6_TINY_DET_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx/resolve/main/inference.onnx",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv6_tiny_det_onnx/resolve/main/inference.onnx"
        )
        private val V6_TINY_REC_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.onnx",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.onnx"
        )
        private val V6_TINY_YML_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.yml",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.yml"
        )

        private val V6_SMALL_DET_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/main/inference.onnx",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/main/inference.onnx"
        )
        private val V6_SMALL_REC_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.onnx",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.onnx"
        )
        private val V6_SMALL_YML_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.yml",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.yml"
        )

        private val V6_MEDIUM_DET_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx/resolve/main/inference.onnx",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv6_medium_det_onnx/resolve/main/inference.onnx"
        )
        private val V6_MEDIUM_REC_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/main/inference.onnx",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/main/inference.onnx"
        )
        private val V6_MEDIUM_YML_URLS = listOf(
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/main/inference.yml",
            "https://hf-mirror.com/PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/main/inference.yml"
        )

        /**
         * Kellenok/PP-OCRv6_manga：在 PP-OCRv6 上做日漫微调，检测/识别都是 PP-OCRv6 结构，
         * 但使用日文 JIS X 0208 字典（19053 行，rec 输出 19055 类 = blank + 字典 + 空格）。
         */
        private const val V6_MANGA_REPO = "Kellenok/PP-OCRv6_manga"
        private val V6_MANGA_DET_URLS = listOf(
            "https://huggingface.co/$V6_MANGA_REPO/resolve/main/det/manga_det.onnx",
            "https://hf-mirror.com/$V6_MANGA_REPO/resolve/main/det/manga_det.onnx"
        )
        private val V6_MANGA_REC_URLS = listOf(
            "https://huggingface.co/$V6_MANGA_REPO/resolve/main/rec/manga_rec.onnx",
            "https://hf-mirror.com/$V6_MANGA_REPO/resolve/main/rec/manga_rec.onnx"
        )
        private val V6_MANGA_KEYS_URLS = listOf(
            "https://huggingface.co/$V6_MANGA_REPO/resolve/main/ppocrv6_dict.txt",
            "https://hf-mirror.com/$V6_MANGA_REPO/resolve/main/ppocrv6_dict.txt"
        )

        internal data class ModelUrls(
            val det: List<String>,
            val rec: List<String>,
            val keys: List<String>,
        )

        internal fun keysFileName(version: PaddleModelVersion): String =
            if (version == PaddleModelVersion.V6_MANGA) FILE_KEYS_TXT else FILE_KEYS_YAML

        internal fun modelDirectoryName(version: PaddleModelVersion): String = version.dirName

        internal fun defaultModelUrls(version: PaddleModelVersion): ModelUrls = when (version) {
            PaddleModelVersion.V5_MOBILE -> ModelUrls(DEFAULT_DET_URLS, DEFAULT_REC_URLS, DEFAULT_KEYS_URLS)
            PaddleModelVersion.V5_KOREAN -> ModelUrls(DEFAULT_DET_URLS, V5_KOREAN_REC_URLS, V5_KOREAN_YML_URLS)
            PaddleModelVersion.V5_ESLAV -> ModelUrls(DEFAULT_DET_URLS, V5_ESLAV_REC_URLS, V5_ESLAV_YML_URLS)
            PaddleModelVersion.V6_TINY -> ModelUrls(V6_TINY_DET_URLS, V6_TINY_REC_URLS, V6_TINY_YML_URLS)
            PaddleModelVersion.V6_SMALL -> ModelUrls(V6_SMALL_DET_URLS, V6_SMALL_REC_URLS, V6_SMALL_YML_URLS)
            PaddleModelVersion.V6_MEDIUM -> ModelUrls(V6_MEDIUM_DET_URLS, V6_MEDIUM_REC_URLS, V6_MEDIUM_YML_URLS)
            PaddleModelVersion.V6_MANGA -> ModelUrls(V6_MANGA_DET_URLS, V6_MANGA_REC_URLS, V6_MANGA_KEYS_URLS)
        }

        internal fun urlsFor(
            userMirror: String?,
            file: String,
            defaults: List<String>,
            choice: LlmMirrorChoice,
        ): List<String> {
            val list = mutableListOf<String>()
            if (userMirror != null) list += ensureSlash(userMirror) + file
            list += orderedDefaults(defaults, choice)
            return list.distinct()
        }

        private fun orderedDefaults(defaults: List<String>, choice: LlmMirrorChoice): List<String> {
            val hfMirror = defaults.filter { it.startsWith(HF_MIRROR_PREFIX) }
            val official = defaults.filterNot { it.startsWith(HF_MIRROR_PREFIX) }
            return when (choice) {
                LlmMirrorChoice.HF_MIRROR -> hfMirror + official
                LlmMirrorChoice.HF_OFFICIAL -> official + hfMirror
                LlmMirrorChoice.CUSTOM -> defaults
            }
        }

        private fun ensureSlash(url: String): String = if (url.endsWith("/")) url else "$url/"

        private const val HF_MIRROR_PREFIX = "https://hf-mirror.com/"
    }
}
