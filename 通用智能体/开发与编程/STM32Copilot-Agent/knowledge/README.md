# 知识库

`search_official_docs` 的 L1 本地检索语料，来自 ST 官方手册按章节切分的 Markdown。

## 已包含（10 章，约 1.2 MB）

| 文件 | 内容 | 为什么带 |
|---|---|---|
| `RM0433_38_TIM1_TIM8.md` | 高级定时器 TIM1/TIM8 | BDTR/MOE/PWM，验收用例 1 直接依赖 |
| `RM0433_08_RCC.md` | 复位与时钟控制 | 时钟树、分频、外设时钟使能 |
| `RM0433_11_GPIO.md` | GPIO | 引脚模式、复用、输出速度 |
| `RM0433_12_SYSCFG.md` | 系统配置 | 引脚复用映射、EXTI 线选择 |
| `RM0433_19_NVIC.md` | 嵌套向量中断控制器 | 优先级分组、抢占 |
| `RM0433_20_EXTI.md` | 外部中断 | 中断线、触发边沿 |
| `RM0433_15_DMA.md` | DMA | 通道、请求映射、传输模式 |
| `RM0433_17_DMAMUX.md` | DMA 请求复用器 | 请求线分配 |
| `RM0433_04_FLASH.md` | 嵌入式 Flash | 启动、扇区、等待周期 |
| `PM0253_04_Cortex-M7_peripherals.md` | Cortex-M7 外设 | NVIC/MPU/Cache/FPU |
| `index.md` | 章节索引 | 记录全部 68 章的页码范围 |

## 未包含

RM0433 其余 53 章与 PM0253 其余 4 章未随仓库提交（合计约 6 MB），主要是 ETH、OTG_HS、HRTIM、FDCAN、SDMMC、LTDC 等与本作业场景无关的外设，以及指令集、修订记录等。

需要时按下面方法自行补齐。

## 自行补齐

1. 准备官方手册：
   - `RM0433`（STM32H7 参考手册）
   - `PM0253`（Cortex-M7 编程手册）
2. 按手册自身章节切分为 Markdown，命名 `<文档编号>_<两位章号>_<slug>.md`。
3. 放到工程画像 `knowledge_index.local_docs_dir` 指向的目录（默认 `knowledge/processed`），并更新 `index.md`。

## 缺失时的行为

本地语料不存在时，`search_official_docs` 按三级降级：

- L1_LOCAL：本地语料命中；
- L2_WEB_OFFICIAL：返回受限官方域名与已核实入口（工具不联网）；
- L3_DOWNLOAD_GUIDE：给出下载指引，不编造直链。

因此未收录的章节也能用，只是 L1 检索不到。
