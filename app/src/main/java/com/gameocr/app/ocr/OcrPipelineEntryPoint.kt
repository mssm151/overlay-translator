package com.gameocr.app.ocr

import com.gameocr.app.data.SettingsRepository
import dagger.hilt.EntryPoint
import dagger.hilt.InstallIn
import dagger.hilt.components.SingletonComponent

/**
 * 仪器测试入口：直接拿到 App 的 OCR 单例与设置，验证完整识别管线（含 CPU/GPU 选择），
 * 不依赖 UI 或手工点击。生产代码不调用。
 */
@EntryPoint
@InstallIn(SingletonComponent::class)
interface OcrPipelineEntryPoint {
    fun paddleOcrEngine(): PaddleOcrEngine

    fun mangaOcrEngine(): MangaOcrEngine

    fun settingsRepository(): SettingsRepository
}
