> Historical documentation from the supplied archive. Use the root README and .env.example for current setup.

# Step 3 云端分类更新（qwen3.8-flash）

本版在用户上传的完整主程序基础上修改 `SpecExtra_framework.py` 和 `Step_3_Qwen_spectrum_type_classification.py`，保留其余处理模块和 MS/PXRD 适配器。另增加离线测试 `test_qwen38_offline.py`。

运行前在 `SpecExtra_framework.py` 顶部填写百炼 API Key、MetaChat API Key，检查 PDF 路径、输出目录和本地布局/分割模型路径。默认 Step 3 使用百炼北京兼容接口 `https://dashscope.aliyuncs.com/compatible-mode/v1` 和 `qwen3.8-flash`，关闭思考模式。若账户使用专属域名或其他地域，请填写控制台提供的对应兼容 URL。Step 6–8 保持 GPT-4o（MetaChat）。

运行：`python SpecExtra_framework.py`。现有 Python 依赖及模型权重不变，Step 3 需要 `openai` SDK。若已运行过 Ollama 分类，建议使用新输出目录以重新分类；原框架的断点恢复机制仍会复用已有公共预处理结果。

原时间统计口径保持不变，仍统计 Step 4–9；原费用和 Token 统计仅计入 Step 6–8 的 MetaChat 调用，不包含 Step 3 百炼费用。批量摘要新增分类模型配置字段，表示本次配置而非历史缓存模型。

离线测试：`python -m unittest -v test_offline test_pxrd_offline test_qwen38_offline`，14 项通过。新增测试采用模拟 API，不代表真实百炼联网验证。

---

以下为原 MS/PXRD 框架说明。

# SpecExtra：PXRD 谱图适配器（PXRD-1.0）

基于上一版 `SpecExtra_framework_and_MS.zip`，新增 PXRD 专用任务适配器，不重新训练模型。Step 1–9、公共数据结构、MS.py 和 common 模块保持不变；注册表新增 PXRD，主程序默认目标改为 PXRD，原测试更新未注册类型检查，新增 PXRD 测试。

## 直接运行

将整个压缩包解压到一个新目录（或仅将 `PXRD.py` 和 `spectrum_adapters.py` 复制到上一版框架目录）。原有模型权重、运行环境及 API 服务由用户提供。编辑 `SpecExtra_framework.py` 顶部：

```python
PDF_PATH = r""
PDF_DIR = r"<your-local-path>"
OUTPUT_ROOT = r"<your-local-path>"
TARGET_SPECTRUM_TYPES = ['PXRD']
START_STEP = 0
OVERWRITE = False
# 同时填写原有模型路径、API key 和模型名称。
```

运行 `python SpecExtra_framework.py`。处理单篇时填写 PDF_PATH，清空 PDF_DIR。若已经完成公共 Step 1–5，则自动复用符合原框架校验条件的公共谱图库。MS 与 PXRD 可分别运行，也可同时选择 `['MS', 'PXRD']`。其余尚未开发的类型不能进行深度分析；`ALL` 不表示仅已注册类型。

## PXRD 专用调整

- Step 6A：继承通用视觉 Prompt 和 schema，附加 PXRD 规则；堆叠图、实验/模拟/参考曲线、棒状衍射图、标记峰及内嵌图仍沿用公共视觉对象。禁止把 Miller 指数或编号识别为分子式或角度，禁止凭峰形推断材料。
- Step 6B：以同一批视觉对象为目标，结合图注与相关正文还原材料/样品身份、谱线归属、实验条件、作者报告的晶胞信息。每个字段必须引用该对象允许使用的真实证据。没有证据则不输出该字段；不造数值。
- Step 7：以材料名称、分子式、样品代称、参考材料/编号及相名称作为候选检索词；同名代称不跨谱图/曲线合并，短编号要求上下文。另允许面板级 PXRD 通用实验方法检索。检索为 PDF 原文文本匹配，不能读取未提供的 CIF 或外部数据库。
- Step 8：使用全文证据补充字段，按对象保留来源及页码，严格区分 `lattice_*` 与 `reference_lattice_*`。原始局部结果不可修改；不一致的字段置于 conflicts，最终字段不武断选取一方。未明确区分的多相/多样品信息留空，当前版本不对单条曲线内多相建立独立结构实体。
- Step 9：沿用原 HTML 布局，展示 PXRD 材料、测量条件、报告晶体数据、标记峰及证据。

## 数据结构

公共视觉 JSON 不变。每个 panel、trace、peak、inset 对象新增 `pxrd_local`（局部信息）和 `pxrd_information`（全文补充后的信息）。后者结构示意：

```json
{
  "status": "RESTORED_FULLTEXT",
  "entity_id": "material_2",
  "fields": {
    "material_name": {
      "value": "Example-MOF-A",
      "evidence": [{"source": "fulltext", "page": 2, "region": "body", "text": "Sample A is Example-MOF-A."}]
    }
  },
  "conflicts": {}
}
```

示例为合成测试数据，不是实际材料记录。所有值保留原文字符串（包括单位和不确定度），未知字段省略而不是填 0 或猜测。注意 `local_formula_resolution.json` 是原框架的兼容文件名，在 PXRD 工作区保存的是 PXRD 局部还原数据而非金属团簇分子式解析结果。

逐谱图输出：`spectrum_visual_information.json`、`local_formula_resolution.json`、`restored_chemical_information.json`、`spectrum_card.html`。文献级输出：`chemical_evidence.json`、`chemical_resolution.json`、`SpecExtra_result.json`、`SpecExtra_cards.html`，位于原框架 `_TYPE_ANALYSIS/PXRD` 工作区相应位置。

## 测试与限制

`python -m unittest -v test_pxrd_offline test_offline`：10 项通过。新增测试覆盖模拟 PXRD Step 5–9、主程序运行/恢复、证据拒绝、短代称检索、冲突保留；旧有 MS/框架回归测试继续通过。测试使用合成 PDF、模拟视觉输出和模拟 LLM，不调用真实 API 或 GPU，不是材料识别准确率的评估。字段与证据原文一致是必要条件，不保证模型的语义归属绝对正确。真实 PDF 排版、OCR 缺失、图例密集、重复代称、复杂材料混合及模型输出质量均需实际验证。文字检索可能漏掉没有可选文本的表格或材料定义。

本版本没有实现 2θ–intensity 曲线数字化、无标签峰坐标测量、晶胞参数精修、参考 CIF 衍射模拟、外部晶体数据库匹配或标准晶格准确率评估。`lattice_*` 是作者报告的参数，不是从 PXRD 图像计算出来的；`reference_*` 是明确引用的参考数据，不表示已经核实或匹配。后续可独立接入已有 IVE 数字化和晶体学验证工具，不改变当前通用框架。
