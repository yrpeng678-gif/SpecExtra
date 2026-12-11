> Historical documentation from the supplied archive. Use the root README and .env.example for current setup.

# SpecExtra 通用框架与 MS 谱图专用适配器

基于用户提供的 `SpecExtra-1209.zip` 重构。没有重新训练模型，没有重写已有 MS 化学推理 Prompt，也没有把 PXRD 当成 MS 来解析。

## 运行方式

解压整个 ZIP，保持所有 Python 文件在同一个目录。原项目需要的模型权重、Python 环境和 API 服务仍由用户提供。先在 `SpecExtra_framework.py` 顶部填写路径、模型及新生成的 MetaChat API Key。默认只处理 MS；单篇模式填写 `PDF_PATH`，留空 `PDF_DIR`；批量模式填写 `PDF_DIR`。

```python
PDF_PATH = r"<your-local-path>"
PDF_DIR = r""
OUTPUT_ROOT = r"<your-local-path>"
TARGET_SPECTRUM_TYPES = ['MS']
START_STEP = 0
OVERWRITE = False
```

```bash
python SpecExtra_framework.py
```

也可使用原来的 `SpecExtra_single_paper.py` 或 `SpecExtra_batch_statistics.py` 入口（均调用同一通用框架，配置在 `SpecExtra_framework.py`）。命令行参数可覆盖配置，例如：

```bash
python SpecExtra_framework.py --pdf "<your-local-path>" --output "<your-local-path>" --target-types MS
python SpecExtra_framework.py --pdf-dir "<your-local-path>" --output "<your-local-path>" --target-types MS
```

`START_STEP=0` 自动恢复；显式 `OVERWRITE=True` 重做所选类型的深度分析，但默认仍可复用有效的纯视觉缓存。Step 1–5 公共缓存和每类谱图的 `_TYPE_ANALYSIS` 工作区独立，保留原有输出文件名和 JSON 结构。新框架识别旧版单篇/批量的 MS 模型签名（批量旧签名仅在原默认 max_tokens=16000 时兼容），仍须满足原 PDF、清单和版本校验。建议先复制一篇旧结果进行验证，不直接在唯一一份生产数据上测试。

## 框架及职责

- Step 1–5：源代码逐字节保留；识别和整理原有13类谱图。
- Step 6A：通用纯视觉转录，禁止图注和正文参与；原始主图/谱线/标记峰/内嵌图的 JSON schema、Prompt、校验和缓存保持不变。
- Step 6B：固定图像观察，调用适配器的 `resolve_local`，结合 caption 和 related text 解析化学信息。证据分块、编号、原文核验可复用。
- Step 7：通用全文读取、证据分组、匹配与去重；具体检索词、嵌入匹配和排序规则由适配器控制。
- Step 8：通用全文还原调度、批量 LLM 请求/缓存、原始观察保护和输出检查；具体化学还原顺序与校验由适配器控制。对 MS 保留原来的代称恢复 → 配体发现 → 配体身份/配位片段恢复 → 元素组成、荷质比诊断流程。
- Step 9：通用 HTML 卡片布局，由适配器渲染专属化学字段。
- `specextra_common.py`：共享 JSON schema、视觉对象遍历、LLM 客户端、缓存、证据分块/编号、批处理、证据核验。
- `MS.py`：从原 Step 6–8、common、Step 9 的化学字段部分及 `thiol_ligand_resolver.py` 提取的真实实现。包括原 MS 任务 Prompt、局部分子式推理、未解代称复审、分子式模板、全文检索规则、配体恢复、特殊硫物种识别、作用域绑定、计数和质量诊断、MS 化学信息卡片。历史 `thiol_ligand_resolver.py` 文件仅为兼容入口。
- `spectrum_adapters.py`：谱图类型与专用模块注册表。当前仅注册 MS。
- `SpecExtra_test10.py`：保留原独立分类评估程序，仅移除其中的硬编码凭据。
- `test_offline.py`：更新了旧的模拟响应，使其符合原项目当前的 compact wire schema 和 ligand match-ID schema；加入重构后的调度和统计测试。

## 开发下一种谱图适配器

增加 `PXRD.py` 时，实现以下接口。这里是接口约定，不是已经完成的 PXRD 实现。

```python
SPECTRUM_TYPE = 'PXRD'
ADAPTER_VERSION = 'PXRD-v1'
EVIDENCE_GROUP = 'materials'
EVIDENCE_ID_PREFIX = 'material'
VISION_PROMPT = None  # None = 原通用视觉 Prompt；也可给出任务专用完整 Prompt，使用公共视觉 schema

# 1. Step 6B：返回保留所有 visual 原始字段的增强 JSON。
def resolve_local(folder, visual, caption, related, llm, overwrite=False): ...

# 2. Step 7：逐个 yield (可哈希分组键, 实体属性字典, 出现位置字典)。
def evidence_requests(row, data): ...

# 3. Step 7：返回原文检索结果，保留页码和文本。
def retrieve_evidence(streams, entity, *, normalized): ...

# 4. Step 8：写入每个谱图目录的 FINAL 以及工作区的 chemical_resolution.json。
#    返回完成的谱图数量，且最终 JSON 必须完整保留 Step 6B 的原有字段。
def restore_fulltext(root, evidence, streams, llm, overwrite=False): ...

# 5. Step 9：返回当前视觉对象对应的专用化学信息 HTML。
def chemical_html(node): ...
```

共享视觉结构不得删除原有字段。适配器可在本地/全文还原阶段附加自定义字段。请保证 `FINAL` (`restored_chemical_information.json`) 和 `chemical_resolution.json` 文件存在，且最终数据不覆盖此前的原始观察。可使用 `specextra_common.make_local_evidence`、`object_image_quotes`、`resolve_batches`、`shared_match_table` 及 Step 7 的 `retrieve_literal_context`。

适配器完成且测试后，注册：

```python
ADAPTERS = {'MS': 'MS', 'PXRD': 'PXRD'}
```

主程序改为 `TARGET_SPECTRUM_TYPES = ['PXRD']` 或 `['MS', 'PXRD']` 即可。尚未实现的适配器会在深度分析前明确报错，不静默回退到 MS。`ALL` 仍表示13种，需全部注册后才能进行全类型深度分析。不同谱图独立结果；多类型共用的 Step 4–5 时间不重复归入各类型平均值。原 MS 统计列保留，增加各类型统计字段。

## 验证与限制

`python -m unittest -v test_offline`：5 个测试通过（无需 GPU、模型权重、API Key 或网络）。测试覆盖公式/电荷解析、视觉连接校验、MS Step 5–9 的模拟 LLM 回归、同一输入的缓存复用、未注册类型拒绝、多类型统计、主程序工作区隔离和旧状态签名恢复。测试用 PXRD 是内存中的纯调度桩，不是实际 PXRD 适配器。

使用相同模拟输入对原始程序与重构程序执行比较，5 个逐谱图 JSON 文件、2 个视觉/局部缓存文件、全文证据、文献级化学解析 JSON 以及 HTML 卡片内容均完全相同（10 项比较）。这不等同于真实文献上的性能评估；没有运行 GPU 提取模型、付费 API 或全套真实文献，尚未验证真实文献效果。原始压缩包不含测试所需的实际模型权重和原始文献。

本次出于安全将原脚本中的 MetaChat 和 DashScope 密钥置换为占位符。建议撤销已公开的旧密钥并重新填写，未变更原 API 地址和模型配置。没有新增 PXRD 的化学逻辑、谱图数字化或晶格验证功能。
