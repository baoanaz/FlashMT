# FlashMT Benchmark

## 测试集

- [`data/colloquial.jsonl`](data/colloquial.jsonl)：12 条模拟日常口语，涵盖随口邀请、缩略语、习语、语气、否定和条件。
- [`data/finance.jsonl`](data/finance.jsonl)：22 条交易短评，含用户提供的 `fin-001/002`，以及本轮新增的 `fin-017` 至 `fin-022`。覆盖期权、歧义缩写、减仓、止损、比较方向、价格与仓位、否定、条件和多行文本。

每条有原文、参考译文、人工核对项和可选的必保标识。`ODTE` 原样保留在数据中，疑似 `0DTE` 是带说明的解释，不默认改写；`SPCX` 不替换成其他证券代码。这两个集合是**开发回归集**，不是正式发布用的独立保留集。公开发布仓库前先确认用户提供的样本可公开。

## 跑 OPUS-MT CPU INT8

在项目根目录执行。以下走官方原始 Marian 权重，不需要用 PyTorch 加载旧版 pickle。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install ctranslate2==4.9.3 sentencepiece==0.2.3

work=$(mktemp -d)
curl -fL 'https://object.pouta.csc.fi/Tatoeba-MT-models/eng-zho/opus-2020-07-17.zip' -o "$work/opus.zip"
printf '%s  %s\n' ab90e5583fa3ec46d8c5c50f106cbd65221978cd052c7e2059981439325ae24b "$work/opus.zip" | sha256sum -c -
unzip -q "$work/opus.zip" -d "$work/opus-original"
ct2-opus-mt-converter --model_dir "$work/opus-original" --output_dir "$work/opus-int8" --quantization int8

python benchmarks/run.py --backend opus --label opus-2020-07-17-int8 \
  --model-dir "$work/opus-int8" --tokenizer-dir "$work/opus-original" \
  --dataset finance --concurrency 1 --threads 4 --repeats 5 \
  --output "$work/opus-finance-c1.json"
```

在 4 vCPU 上测 4 并发时，建议从 `--concurrency 4 --threads 1` 开始，保持推理用线程总预算约为 4；每台机器按实际核数调整。将 `--dataset finance` 换为 `--dataset colloquial` 单独测口语。依赖、模型和完整报告不要提交到公开仓库。

## 金融规范化对照

给上面的 OPUS 命令加 `--normalize-finance` 做规范化 A/B，再加 `--protect-entities` 做占位符回填实验（只接已识别格式，任何实体占位符丢失或重复都拒绝）。不需要模型的对照：

```bash
python3 benchmarks/run.py --backend rules --label finance-rules \
  --dataset finance --concurrency 4 --repeats 5 --deadline-ms 3000
```

`rules` 只翻译整句匹配的明确结构，原样拷贝代码、价格、日期和比例；不支持和歧义样本属于拒译，不算成功或准确率。参见[第二轮实测](finance-normalization.md)。

## 跑 Hy-MT3 或业务 HTTP API

使用官方 [Hy-MT3 GGUF](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) 的 `Hy-MT3-1.8B-Q4_K_M.gguf`。准备好 `llama-server` 后，在一终端运行服务，另一终端执行测评：

```bash
llama-server -m /path/to/Hy-MT3-1.8B-Q4_K_M.gguf --alias hy-mt3 \
  --host 127.0.0.1 --port 8080 -t 4 -tb 4 -c 2048 -np 1 \
  --no-cache-prompt --cache-ram 0 --reasoning off

python3 benchmarks/run.py --backend llama --label hy-mt3-q4-k-m \
  --endpoint http://127.0.0.1:8080/v1/chat/completions --model hy-mt3 \
  --dataset finance --concurrency 1 --repeats 5
```

4 并发时配 `llama-server -np 4` 和运行器 `--concurrency 4`。此处用直接翻译提示，不注入词表，以便建立原始模型基线。若测接入了词表或译后校验的业务服务，另跑一组 `--backend http`。HTTP 模式发送 `{"text":"…"}`，读取 `{"translation":"…"}`；支持从环境变量 `FLASHMT_API_KEY` 读取 Bearer key。没有确认权限前，不把用户提供的原句发送给 Keson 或其他外部服务。

```bash
python3 benchmarks/run.py --backend http --label flashmt-api-local \
  --endpoint http://127.0.0.1:8000/v1/translate --dataset colloquial --repeats 5

PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```

## 如何读报告

- 报告按测试集给出正常返回率、错误分类和成功请求 P50/P95/P99；分别计算尝试 QPS 和成功 QPS。口语与金融建议分开跑；P99 在小样本下通常接近最慢值。计时从工作线程开始处理到译文返回，启动/预热、客户端排队和自动质检不计入单请求时延；吞吐仍含整轮调度开销。OPUS 模式是同进程推理，HTTP 模式每请求重新连接，含连接及网络成本，不是长连接或服务端单独耗时。
- 时效目标 1 秒，`--deadline-ms` 不得超过 3000；过期输出不进入报告，超时/忙碌/拒译保留在失败分母中。后台原生推理或网络调用不保证能被 Python 立即取消，仍占用槽位直到结束；槽位满直接报忙，不排新推理、不重试。报告的 1 秒达成率以**全部请求**为分母。
- 自动提示比对数字、百分号和必保标识，支持 `.45` 与 `0.45`、千分位和全角字符；**提示不是准确率**。中文数字、单位换写、`ODTE` 改为 `0DTE` 等可能触发提示；买卖对调、数字错配也可能不触发。每条记录带参考译文与人工核对项，人工复核时按用例 ID 标记通过 / 关键错误 / 无可审译文，另记流畅度。不要用重复请求增加质量样本量。
- 重复使用 `--case-id fin-001 --case-id fin-002` 可只跑两个回归样本；这不是全量测评。`--output` 仅创建新文件，省略则输出 JSON 到 stdout；报告包含原文和译文，仅对可保存语料使用。报告带语料 SHA-256、模式、配置和运行标签。对照测评请记录实际服务版本、硬件和负载，并保留 1/4 并发分组。要对外承诺延迟，仍需独立保留集、正式的 BERO 压测及目标客户网络测试。
