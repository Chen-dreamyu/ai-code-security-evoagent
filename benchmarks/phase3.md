# 第三阶段 · 从调用关系到模型输入

## 用两个文件跟一遍

假设 price.py 的 total 已经把分换成了元，ui.py 的 show 却仍然除以 100。输入 1234 分，正确显示值是 12.34 元，两个函数先后除以 100 会得到 0.1234 元。

```python
# price.py
def total(cents):
    return cents / 100

# ui.py
def show(cents):
    return total(cents) / 100
```

[两批输入](../tests/review_costs.py)在两个函数内各加一行填充注释，把 Diff 上限设为 512 Token，稳定触发分批。下列步骤解释这两行 return 怎样进入同一个模型请求。

1. [BatchReview.run](../evoagent/batch_review.py) 先读存档。新任务在创建 ReviewPlan 时调用 task_symbols，得到本次运行共享的符号索引。两个 Worker 共用这份索引。续跑已有计划时保留原分批，只有再次调用 symbol 工具才按需重建索引。
2. [SymbolIndex.build](../evoagent/code_context.py) 先处理改动的文件。提供仓库根目录时比对新侧行号和文本，包括上下文行。没有匹配的工作副本时，逐个解析新侧 Hunk，用起始行偏移还原行号并标记 partial。删除行仍由原分批器审查，当前索引不重建旧版语法树。行比对不能证明整个仓库与提交版本相同。
3. [parse_source 和 _resolve](../evoagent/code_context.py) 从 Tree-sitter 语法树中提取声明和引用位置。show 内部的 total(cents) 是调用，map(total, values) 只是引用。限定名、所在文件和作用域用于筛选候选。解析后仍有多个候选就跳过。Java 重载、接口派发、动态属性、跨包别名和不完整的 Hunk 都可能导致误连或漏连。
4. [DependencyGraph 和 SemanticLayout](../evoagent/code_context.py) 保留调用方向和行号。两个端点都在本次改动内时，把对应 Hunk 关联起来。[plan_batches](../evoagent/review_batches.py) 优先相邻装箱，大块尽量在下个声明前切开，放不下继续按行、长行片段拆分。[ReviewPlan](../evoagent/review_planning.py) 继续按风险排序，保存 links 和原始范围。关联不会跳过其余代码。
5. [TaskMemory.joint_review](../evoagent/task_memory.py) 从计划里找另一端。即使第一批正在审查、第二批还没有结论，也能取到第二批已提交的代码。每批至多两组，组内最多三行，每行最多 160 字符，列表估算上限 620 Token。同一批已有的代码无需再摘录。拆批后按文件和行号重新找相关子批，最多看关注行、首批和末批。
6. [TaskMemory.for_batch](../evoagent/task_memory.py) 只从本任务 done 中找已完成的相关批次。最多三条关联，每条最多两个问题的规则、行号和标题，列表估算上限 400 Token。没有记录就不注入。计划和结果检查点足以重建视图，旧计划没有 links 时照常审查。
7. [AgenticReviewer._model_diff](../evoagent/agentic_core.py) 把 joint_review 交给 Worker 和盲审 Critic。上一批的 task_memory 只交给 Worker。候选仍须定位到当前批次的变更行。symbol 工具的推断结果标记为 symbol_hint，不能独立满足强证据要求。
8. [BoundedRole.run](../evoagent/agentic_core.py) 保留本轮原始 observations。[recall_registry](../evoagent/evidence.py) 从成功结果优先选取 changed_line、read_file 和 symbol 的 ID，最多两个。recall_evidence 允许按字符偏移读取当前角色本轮已有的结果，每次最多 320 个字符，不重新读文件，也不生成新证据。回查会占用一个动作，仍受步数、时间和 Token 限制。原始结果只保留到本轮结束。
9. [MeteredClient](../evoagent/batch_review.py) 在发送前按完整请求检查输入、角色及任务余额。必要时先移除工作记忆、召回、概览、联合片段等辅助信息，再压缩可见观察。证据 ID 优先保留，极端预算下也会丢弃。若当前 Diff 仍过大，外层再尝试拆批。

索引限制为 150 个候选文件、单个解析单元 256 KiB、累计 4 MiB、512 个解析片段。计划最多保存 256 条关联。这些限额只影响上下文补充，不减少 Diff 的审查范围。处理不同请求时不会共享符号索引或原始观察。

## 在仓库根目录复现

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python tests/compare_review_costs.py --linked
python tests/compare_review_costs.py --phase3
python tests/review_costs.py
```

对照脚本使用本地 Git 历史里的 65694f9 和 6f1d83a。每次从提交快照提取项目代码，在临时目录里使用同一个模拟客户端和 SQLite，角色预算 24000，任务预算 64000。模型调用数按实际经过客户端的请求统计，Token 由项目估算。未使用真实模型，未测试网络延迟、供应商账单或真实检出率。

| 同一输入 | 第二阶段 | 第三阶段 |
|---|---:|---:|
| 单位换算案例完成批次 | 2/2 | 2/2 |
| 案例模型调用 | 7 | 7 |
| 案例估算 Token | 18085 | 19373 |
| 同时含两条 return 的 Worker 请求 | 0/4 | 4/4 |
| 100 个受控 PR 调用 | 406 | 406 |
| 100 个受控 PR 估算 Token | 1190815 | 1191216 |
| 完全匹配样本 | 80/100 | 80/100 |
| TP / FP / FN | 25 / 5 / 15 | 25 / 5 / 15 |

跨文件案例的成本回放让模拟模型始终返回空结果。另一个[服务级测试](../tests/test_batched_review.py)让模拟 Worker 仅在看到两端代码时提交候选，验证 Critic 收到联合片段，最终报告只保留当前批次合法位置。两项实验分别检查输入覆盖和后续处理。

1 MiB 注释样例在第三阶段计划为 35 批，完成一批后因预算暂停。当前结果不能代表完整审查所需成本。
