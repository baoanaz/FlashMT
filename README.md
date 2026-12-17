# FlashMT
Flash Machine Translation：面向英文交易博主短文本的低延迟、自托管英译简中 API。优先保留原文的交易方向、条件、价格和仓位；不生成投资建议，也不提供下单信号。

**当前状态：Benchmark 已可运行，公开 API 尚未实现。** 见 [运行方法](benchmarks/README.md)、[首轮基线](benchmarks/baseline.md)及[金融规范化实测](benchmarks/finance-normalization.md)。时效目标 **1 秒内**，**3 秒以上不返回译文**。

## 首版建议

整句语义明确的高频金融短评优先走窄规则，直接保留证券代码、价格、比例和日期；不支持的格式不自动放行。**OPUS-MT + CTranslate2 INT8** 仍作低延迟对照，当前 CPU 配置的 Hy-MT3 已因超时排除。Keson / Gemini 待拿到可调用入口后按同一时限评测。

## 目录结构

```text
.
├── README.md
├── docs/                         # 市场调研、技术选型和 MVP 设计
│   └── translation-design.md
├── src/flashmt/                   # 计划中的 Python 服务
│   ├── api/                      # HTTP 路由、请求/响应契约、鉴权与限流
│   ├── pipeline/                 # 预处理、术语匹配、译后校验
│   └── engines/                  # 本地模型与外部翻译服务适配器
├── resources/glossary/            # 可版本化的金融术语表
│   └── example.csv               # 示例，尚未接入服务
├── tests/                        # 数值、方向、否定、条件等回归测试
├── benchmarks/                   # 日常口语 / 金融交易语料、测评运行器与结果
└── deploy/                       # BERO 部署与反向代理配置（待实现）
```

[调研、架构、API 草案和验收计划 →](docs/translation-design.md)
