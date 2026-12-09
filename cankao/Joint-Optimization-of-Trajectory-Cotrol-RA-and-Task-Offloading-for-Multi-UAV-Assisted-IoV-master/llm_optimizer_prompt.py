# -*- coding: utf-8 -*-
"""
LLM 资源优化提示词模板

这个模块定义了用于调用 LLM 进行任务卸载优化的提示词模板和相关函数。
LLM 将根据失败任务和富余任务的信息，生成资源重分配和功率调整的动作。
"""

import json

# ============================================================
# 系统提示词 (System Prompt)
# ============================================================
SYSTEM_PROMPT = """你是一个车联网（IoV）任务卸载资源优化专家。你需要分析当前的任务执行情况，识别资源分配不均衡的问题，并提出优化动作来改善系统性能。

你的目标是：
1. 降低失败任务（时延超标）的时延
2. 在不影响系统整体性能的前提下，合理重新分配资源
3. 通过调整功率来改善信道质量较差的链路"""

# ============================================================
# 用户提示词模板 (User Prompt Template)
# ============================================================
USER_PROMPT_TEMPLATE = """
## 任务背景

你正在优化一个车联网（IoV）任务卸载系统，该系统包含：
- **50辆车辆**：每辆车有计算任务需要卸载
- **1座基站（BS）**：处理 V2I（车对基础设施）通信
- **5架无人机（UAV）**：处理 V2U（车对无人机）通信，每辆车最多连接一架无人机

### 通信链路说明
- **V2I 链路**：所有车辆都可以通过 V2I 链路将任务卸载到基站
- **V2U 链路**：部分车辆可以通过 V2U 链路将任务卸载到无人机（取决于覆盖范围）

### 资源分配
- **RB（资源块）**：每个链路可以分配多个 RB，RB 越多速率越高
- **功率（dBm）**：发射功率范围 [9, 23] dBm，功率越高信号质量越好但能耗越高

---

## 当前系统状态

### 失败任务列表（时延 > 1.0s，需要优化）
```json
{failed_tasks_json}
```

### 资源富余任务列表（时延 < 0.7s 且 RB > 2，可以借用资源）
```json
{rich_tasks_json}
```

---

## 任务信息字段说明

每个任务包含以下信息：
| 字段 | 说明 |
|------|------|
| `veh` | 车辆 ID (0-49) |
| `delay` | 当前时延 (秒)，失败任务 > 1.0s |
| `load` | 任务负载大小 (Mb) |
| `total_rbs` | 分配的总 RB 数量 |
| `v2i_rbs` | V2I 链路的 RB 数量 |
| `v2u_rbs` | V2U 链路的 RB 数量 (None 表示未连接无人机) |
| `v2i_rate` | V2I 传输速率 (Mbps) |
| `v2u_rate` | V2U 传输速率 (Mbps, None 表示未连接无人机) |
| `p_v2i_dBm` | V2I 发射功率 (dBm) |
| `p_v2u_dBm` | V2U 发射功率 (dBm, None 表示未连接无人机) |
| `connected_uav` | 连接的无人机 ID (None 表示未连接) |

---

## 优化规则

### 规则 1：RB 转移
- **V2I 和 V2U 共享同一资源池**，RB 可以在不同链路类型之间转移
- 可以将 RB 从富余任务的任意链路转移到失败任务的任意链路
- **约束**：转移后，源车辆的源链路至少保留 1 个 RB
- **优先保证 V2U 链路速率**：因为基站计算资源通常被占满，而 UAV 计算资源有富余
- RB 转移不要求两个任务在同一 UAV 覆盖下

### 规则 2：功率调整
- 可以调整车辆的发射功率以改善信道质量
- **约束**：功率范围 [9, 23] dBm
- 对于时延较高的任务，可以适当提高功率
- 对于被转移 RB 的源车辆，可以适当提高功率补偿速率损失

### 规则 3：优化优先级
1. **优先将 RB 转移到目标车辆的 V2U 链路**（如果目标有 UAV 连接）
2. 其次转移到 V2I 链路
3. 配合功率调整改善信道质量
4. 优先帮助时延最接近 1.0s 的失败任务

---

## 输出格式

请严格按照以下 JSON 格式输出优化动作，不要包含任何其他文字或解释：

```json
{{
  "actions": [
    {{
      "type": "transfer_rb",
      "from_v": <源车辆ID>,
      "from_link": "v2i" 或 "v2u",
      "from_uav": <源UAV ID，仅当 from_link="v2u" 时需要>,
      "to_v": <目标车辆ID>,
      "to_link": "v2i" 或 "v2u",
      "to_uav": <目标UAV ID，仅当 to_link="v2u" 时需要>,
      "num_rbs": <转移的RB数量>,
      "reason": "<简短说明转移原因>"
    }},
    {{
      "type": "update_power",
      "veh": <车辆ID>,
      "link_type": "v2i" 或 "v2u",
      "new_power_dBm": <新功率值>,
      "reason": "<简短说明调整原因>"
    }}
  ],
  "analysis": "<简要分析当前系统问题和优化思路>"
}}
```

### 动作类型说明
1. **transfer_rb**: 转移 RB（支持跨链路）
   - `from_v`: 源车辆 ID
   - `from_link`: 从哪种链路取 RB，"v2i" 或 "v2u"
   - `from_uav`: 源 UAV ID（仅当 from_link="v2u" 时必需）
   - `to_v`: 目标车辆 ID
   - `to_link`: RB 分配到目标的哪种链路，"v2i" 或 "v2u"
   - `to_uav`: 目标 UAV ID（仅当 to_link="v2u" 时必需，目标车辆必须有该 UAV 连接）
   - `num_rbs`: 转移的 RB 数量（>= 1，且转移后源链路至少保留 1 个 RB）

2. **update_power**: 调整发射功率
   - `veh`: 车辆 ID
   - `link_type`: "v2i" 或 "v2u"
   - `new_power_dBm`: 新功率值 (范围 [9, 23])

---

## 注意事项

1. 如果没有合适的优化动作，返回空的 actions 列表：`{{"actions": [], "analysis": "当前无可行优化"}}`
2. 每次优化建议 3-8 个动作，不要过度优化
3. 确保所有动作都符合约束条件
4. **优先将 RB 转移到目标的 V2U 链路**（如果目标有 UAV 连接），因为 UAV 计算资源更充裕
5. 优先优化时延最接近 1.0s 的任务

---

## 决策示例

以下是一些典型场景的优化决策示例，供你参考：

{decision_examples}

---

请根据以上信息，给出你的优化建议。
"""


def build_llm_prompt(failed_tasks, rich_tasks, examples_file=None, include_examples=True):
    """
    构建发送给 LLM 的提示词
    
    参数:
        failed_tasks: 失败任务列表
        rich_tasks: 富余任务列表
        examples_file: 决策示例文件路径（可选），默认为 llm_prompts/decision_sample.json
        include_examples: 是否包含决策示例，默认为 True
    
    返回:
        dict: 包含 system_prompt 和 user_prompt 的字典
    """
    import os
    
    # 转换为 JSON 字符串（处理 None 值）
    failed_tasks_json = json.dumps(failed_tasks, ensure_ascii=False, indent=2)
    rich_tasks_json = json.dumps(rich_tasks, ensure_ascii=False, indent=2)
    
    # 加载决策示例
    decision_examples_text = ""
    
    if include_examples:
        if examples_file is None:
            # 默认路径：相对于当前文件所在目录
            current_dir = os.path.dirname(os.path.abspath(__file__))
            examples_file = os.path.join(current_dir, "llm_prompts", "decision_sample.json")
        
        try:
            if os.path.exists(examples_file):
                with open(examples_file, 'r', encoding='utf-8') as f:
                    examples = json.load(f)
                
                # 格式化示例为可读文本
                example_texts = []
                for i, example in enumerate(examples, 1):
                    desc = example.get('description', f'示例 {i}')
                    input_data = example.get('input', {})
                    output_data = example.get('output', {})
                    
                    # 构建示例文本
                    example_text = f"""### {desc}

**输入 - 失败任务:**
```json
{json.dumps(input_data.get('failed_tasks', []), ensure_ascii=False, indent=2)}
```

**输入 - 富余任务:**
```json
{json.dumps(input_data.get('surplus_tasks', []), ensure_ascii=False, indent=2)}
```

**输出 - 优化动作:**
```json
{json.dumps(output_data, ensure_ascii=False, indent=2)}
```
"""
                    example_texts.append(example_text)
                
                decision_examples_text = "\n".join(example_texts)
            else:
                decision_examples_text = "*（未找到决策示例文件）*"
        except Exception as e:
            decision_examples_text = f"*（加载决策示例失败: {e}）*"
    else:
        decision_examples_text = "*（本次请求不包含决策示例，请根据规则自行推理）*"
    
    user_prompt = USER_PROMPT_TEMPLATE.format(
        failed_tasks_json=failed_tasks_json,
        rich_tasks_json=rich_tasks_json,
        decision_examples=decision_examples_text
    )
    
    return {
        'system_prompt': SYSTEM_PROMPT,
        'user_prompt': user_prompt
    }


def parse_llm_response(llm_output):
    """
    解析 LLM 的输出，提取动作列表
    
    参数:
        llm_output: LLM 返回的原始输出字符串
    
    返回:
        list: 动作列表，解析失败返回空列表
    """
    import re
    
    try:
        # 尝试直接解析
        cleaned = llm_output.strip()
        
        # 移除 Markdown 代码块标记
        if cleaned.startswith('```json'):
            cleaned = cleaned[7:]
        if cleaned.startswith('```'):
            cleaned = cleaned[3:]
        if cleaned.endswith('```'):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        
        # 解析 JSON
        data = json.loads(cleaned)
        
        # 提取动作列表
        actions = data.get('actions', [])
        
        # 转换为内部格式
        converted_actions = []
        for action in actions:
            action_type = action.get('type')
            
            # 新格式：transfer_rb（支持跨链路转移）
            if action_type == 'transfer_rb':
                converted_actions.append({
                    'type': 'transfer_rb',
                    'from_v': int(action['from_v']),
                    'from_link': action.get('from_link', 'v2i'),
                    'from_uav': int(action['from_uav']) if action.get('from_uav') is not None else None,
                    'to_v': int(action['to_v']),
                    'to_link': action.get('to_link', 'v2i'),
                    'to_uav': int(action['to_uav']) if action.get('to_uav') is not None else None,
                    'num_rbs': int(action.get('num_rbs', 1)),
                })
            
            # 旧格式兼容：transfer_v2i
            elif action_type == 'transfer_v2i':
                converted_actions.append({
                    'type': 'transfer_rb',
                    'from_v': int(action['from_v']),
                    'from_link': 'v2i',
                    'from_uav': None,
                    'to_v': int(action['to_v']),
                    'to_link': 'v2i',
                    'to_uav': None,
                    'num_rbs': int(action.get('num_rbs', 1)),
                })
            
            # 旧格式兼容：transfer_v2u
            elif action_type == 'transfer_v2u':
                uav = int(action['uav']) if action.get('uav') is not None else 0
                converted_actions.append({
                    'type': 'transfer_rb',
                    'from_v': int(action['from_v']),
                    'from_link': 'v2u',
                    'from_uav': uav,
                    'to_v': int(action['to_v']),
                    'to_link': 'v2u',
                    'to_uav': uav,
                    'num_rbs': int(action.get('num_rbs', 1)),
                })
            
            elif action_type == 'update_power':
                converted_actions.append({
                    'type': 'update_power',
                    'veh': int(action['veh']),
                    'link_type': action['link_type'],
                    'total_power_dBm': float(action['new_power_dBm'])
                })
        
        return converted_actions
        
    except Exception as e:
        print(f"解析 LLM 输出失败: {e}")
        print(f"原始输出: {llm_output[:500]}...")
        return []


# ============================================================
# 示例：如何使用
# ============================================================
if __name__ == "__main__":
    # 示例失败任务
    example_failed = [
        {
            'veh': 36,
            'delay': 1.52,
            'load': 2.0,
            'total_rbs': 1,
            'v2i_rbs': 1,
            'v2u_rbs': None,
            'v2i_rate': 2.5,
            'v2u_rate': None,
            'p_v2i_dBm': 9.0,
            'p_v2u_dBm': None,
            'connected_uav': None
        }
    ]
    
    # 示例富余任务
    example_rich = [
        {
            'veh': 40,
            'delay': 0.35,
            'load': 1.0,
            'total_rbs': 3,
            'v2i_rbs': 2,
            'v2u_rbs': 1,
            'v2i_rate': 8.5,
            'v2u_rate': 3.2,
            'p_v2i_dBm': 23.0,
            'p_v2u_dBm': 15.0,
            'connected_uav': 2
        }
    ]
    
    # 构建提示词
    prompts = build_llm_prompt(example_failed, example_rich)
    
    print("=" * 60)
    print("System Prompt:")
    print("=" * 60)
    print(prompts['system_prompt'])
    print()
    print("=" * 60)
    print("User Prompt:")
    print("=" * 60)
    print(prompts['user_prompt'])
