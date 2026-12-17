# FlashMT：金融短文本英译中调研与设计

## 1. 建议

以 **BERO VPS 上常驻的 OPUS-MT + CTranslate2 INT8** 做首个低延迟基线；以 **腾讯 Hy-MT3-1.8B 官方 GGUF Q4_K_M + llama.cpp** 做同机质量对照，以 **Keson 现有 Gemini 服务**做远程对照。最终只选一个默认引擎。先按 CPU 优先设计，BERO 的 vCPU、指令集、可用内存、GPU 和现有模型负载均未盘点，下面的时延是验收目标，不是实测或 SLA。

- OPUS 若同时达到质量和延迟门槛，就用它作为默认；不用为每个请求额外调一次大模型。
- OPUS 若漏译条件或翻反方向，即使够快也不上线。如果 Hy-MT3 质量达标且延迟合格，就让 Hy-MT3 做默认。两者都不合格，先换算力或与使用方重定时延目标，不把低质量结果包装成成功。
- MVP 不做自动远程降级。Gemini 先做离线对照；以后若需要，可做显式选择的独立质量路线，须得到客户允许再把原文发给第三方。

## 2. 候选方案与市场取舍

| 方案 | 已核对的能力 | 对 FlashMT 的价值与代价 |
| --- | --- | --- |
| [OPUS-MT en-zh](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh) + [CTranslate2](https://opennmt.net/CTranslate2/guides/transformers.html#marianmt) | 模型卡标为 Apache-2.0；CTranslate2 支持 MarianMT 转换和 [INT8](https://opennmt.net/CTranslate2/quantization.html) | 优先测本地 CPU 尾延迟；模型不是为交易短评训练，术语、习语与省略句可能翻错，不假设可硬注入任意术语。 |
| [Hy-MT3-1.8B GGUF](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) + llama.cpp | 官方模型卡标为 Apache-2.0，给出术语提示模板和 llama.cpp 部署说明；Q4_K_M 权重文件约 1.35 GB（不等于运行内存） | 腾讯已有比 HY-MT1.5 更新的同尺寸方案，优先测这一版。生成式推理的延迟受输出长度、线程和机器负载影响；术语提示不是强制约束，厂商通用结果不能代替金融实测。 |
| [Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) / [HY-MT1.5-1.8B](https://huggingface.co/tencent/HY-MT1.5-1.8B) | Hy-MT2 模型卡标为 Apache-2.0，并有官方 GGUF；HY-MT1.5 也支持术语和上下文提示，但其[社区许可证](https://huggingface.co/tencent/HY-MT1.5-1.8B/blob/main/License.txt)有地区限制及额外分发/商业条款 | 首轮不并行运维三个版本。如 BERO 已经常驻其中一个，可加测；对外发布或托管前按确切版本核对许可，不能把新旧版本的许可混用。 |
| Keson / [Gemini](https://ai.google.dev/gemini-api/docs/structured-output) | 官方支持结构化输出；现有 Keson 服务的实际模型、配置和 SLA 未核验 | 可低成本建立质量对照；远程链路、配额和数据外发条款影响上线，且 JSON 格式正确不代表译文正确。 |
| [Google Cloud Translation Advanced](https://cloud.google.com/translate/docs/advanced/glossary)、[DeepL API](https://developers.deepl.com/api-reference/multilingual-glossaries)、[Azure Translator](https://learn.microsoft.com/en-us/azure/ai-services/translator/text-translation/how-to/use-dynamic-dictionary) | 分别提供 Glossary、多语言术语表 API、动态词典；具体语言对和限制须按各自接口核查 | 如果以后需要托管 SLA，可先选 Google 的 Glossary 做云端 A/B；深测前先查英译简中术语功能、VPS 到服务的 P95、计费与数据处理条款。不需要为 MVP 同时接三家。 |

## 3. MVP 架构

```text
客户端 → TLS 反代 → FastAPI（鉴权、限额、长度限制）
                    → 预处理 / 术语匹配
                    → 有界推理队列 → 常驻翻译引擎
                    → 数值 / 方向 / 条件校验
                    → JSON 结果或明确错误
```

1. **预处理**：保留原始行序和条件分句，只清理明确无语义的空白。按上下文识别 `$TSLA`、`$182.50`、`-2%`、`1.5R`、`4H`、区间和比较符；不要把 `$TSLA` 当作金额，也不要转成浮点数或擅自换算。优先比较源文和译文中的关键值及其关联对象；若使用占位符，须先证明所选模型能稳定保留并还原，否则用原文直译后校验。禁止悄悄截断输入或输出。
2. **金融术语**：按词边界和最长短语匹配，可版本化。Hy-MT 只提示本次命中的术语；OPUS 先直译，检查命中和译法，不做全局替换。`short squeeze` 与 `short`、`cover` 在不同上下文里的含义不同；词表是辅助，不是生成交易语义的规则引擎。
3. **推理**：模型在启动时加载并预热；未预热不就绪。先用一个常驻实例和有界并发，分别测线程数和并发，避免 API 工作进程各自复制大模型，或与 VPS 上已有模型抢 CPU/RAM。OPUS 从 `beam_size=1` 开始，量化与解码参数变更后一起跑质量回归。首版不为凑批次主动等待，也不引入 Redis 或数据库；只有确认存在大量重复请求时再评估缓存。
4. **校验**：按行或分句检查关键值是否漏掉、增加或错配，不能只比较全篇数字集合。覆盖做多/做空、开仓/平仓、涨破/跌破、否定与条件；能确定错译就拒绝返回，无法通过简单规则确认的语义交给评测门槛和人工抽检，不宣称规则能检测所有错译。不要自动修补价格或方向。
5. **对外运行**：VPS 只对外提供 HTTPS API，推理端口留在本机；按客户发放密钥并限流，并记录请求 ID、耗时、引擎和错误类型，默认不记录或缓存原文、译文与密钥。设定最长输入、请求截止时间和有界队列：配额超限返回 `429`，服务繁忙或超时返回 `503`。在 GitHub 发布源码时不提交模型权重、客户样本、密钥或部署环境变量；项目源码许可证与依赖/模型许可分别确认，如分发权重或镜像须保留适用的许可证和声明。

## 4. API 草案

`POST /v1/translate`，固定英文 → 简体中文，认证可用 `Authorization: Bearer <key>`。首版只做文本翻译；不推断没有明确写出的买卖点，也不输出结构化下单字段。

```json
{"text":"Go long only above $182.50. Stop at $179. No entry below VWAP."}
```

```json
{
  "request_id": "tr_example",
  "translation": "仅在价格高于 $182.50 时做多。止损价为 $179。价格低于 VWAP 时不入场。",
  "source_lang": "en",
  "target_lang": "zh-Hans"
}
```

这是契约示例，不是模型实测输出。空文本或超长输入返回 `422`；已检测到关键事实不一致且无可信译文时返回 `502`，错误码 `TRANSLATION_VALIDATION_FAILED`，不带不可靠的译文。

## 5. BERO 验收计划

1. **盘资源**：记录 CPU 型号/指令集、可用 vCPU、空闲内存、是否有 GPU，以及现有负载；记录模型 revision、量化文件、推理版本和线程数。基线和候选先在同一台 VPS 上跑，尽量固定背景负载。
2. **做评测集**：先收集约 100–200 条有权使用的脱敏交易短评，切分调试集和保留测试集，补齐做多/做空、条件/否定、止盈止损错配、价格区间、仓位比例、俚语和多行文本。人工标注关键事实与参考译法，再盲评 OPUS、Hy-MT3 和 Keson/Gemini。区分流畅度、术语准确率和关键误译率；同时报告正常返回率，不能靠拒绝大部分输入过关。
3. **压延迟**：按输入 1–30、31–60、61–120 个英文词分桶，分别测冷启动与热路径、单并发和 4 并发，无缓存。从目标客户网络测完整 HTTPS，报告 P50/P95/P99、吞吐、内存、失败率和全部请求的 1 秒达成率。客户侧目标 **1 秒内**，**3 秒是结果硬上限**；预算包含接入、调度、推理、校验和返回，服务端需预留网络余量、提前截断。超时直接返回错误，不补发译文，不重试或串行降级；没有空闲推理槽位就拒绝。首轮性能数字不是 SLA。
4. **上线门槛**：保留测试集中，成功返回的译文不得出现已人工判定的方向、否定、触发条件、价格或仓位错误；暂定正常返回率 ≥ 99%。这些是测试集门槛，不是生产零错误保证。若两个本地方案都达标，优先选尾延迟更低、运维成本更低的方案；都不达标时，先定位质量、吞吐或网络瓶颈，再决定升级硬件或调整路线。
