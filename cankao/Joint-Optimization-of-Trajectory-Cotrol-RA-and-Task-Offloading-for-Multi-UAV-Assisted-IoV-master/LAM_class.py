# -*- coding: utf-8 -*-
import os
import json
import base64
import re
import numpy as np
from openai import OpenAI
from PIL import Image # 引入 Pillow 用于创建占位符图片

class CommunicationOptimizer:
    def __init__(self, api_key=None,  # 请替换为你的有效 API Key
                 base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                 output_base_dir="llm_outputs",  # 新增：定义输出文件根目录
                 image_input_dir="prompt_image"):  # 新增：定义图片输入目录
        """初始化通信优化器，设置 API 客户端和文件目录"""
        api_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
        base_url_deepseek = "https://api.deepseek.com/v1"
        api_key_deepseek1 = os.environ.get("DEEPSEEK_API_KEY_1") or os.environ.get("DEEPSEEK_API_KEY")
        api_key_deepseek2 = os.environ.get("DEEPSEEK_API_KEY_2") or os.environ.get("DEEPSEEK_API_KEY")
        if api_key == "sk-xxx" or not api_key:
             raise ValueError("请提供有效的 OpenAI API Key")
        self.client_aliyun = OpenAI(api_key=api_key, base_url=base_url)
        self.client_aliyun2 = OpenAI(api_key=api_key, base_url=base_url)
        self.client_deepseek1 = OpenAI(api_key=api_key_deepseek1, base_url=base_url_deepseek)
        self.client_deepseek2 = OpenAI(api_key=api_key_deepseek2, base_url=base_url_deepseek)

        # --- 目录设置 ---
        self.output_base_dir = output_base_dir
        self.image_input_dir = image_input_dir
        # 定义具体的子目录
        self.uav_position_output_dir = os.path.join(self.output_base_dir, "uav_positions")
        # (如果需要为功率和资源分配结果保存文件，也可以在这里定义它们的目录)
        # self.power_output_dir = os.path.join(self.output_base_dir, "power_allocations")
        # self.resource_output_dir = os.path.join(self.output_base_dir, "resource_allocations")

        # --- 创建目录 ---
        os.makedirs(self.output_base_dir, exist_ok=True)
        os.makedirs(self.image_input_dir, exist_ok=True)
        os.makedirs(self.uav_position_output_dir, exist_ok=True)
        # os.makedirs(self.power_output_dir, exist_ok=True) # 如果需要保存功率结果
        # os.makedirs(self.resource_output_dir, exist_ok=True) # 如果需要保存资源结果

        print(f"API客户端初始化完成，使用模型端点: {base_url}")
        print(f"LLM 输出文件根目录: {self.output_base_dir}")
        print(f"  - UAV 位置输出目录: {self.uav_position_output_dir}")
        print(f"LLM 图片输入目录: {self.image_input_dir}")

    def _encode_image(self, image_path):
        """将本地图片编码为 Base64 格式"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")
        except FileNotFoundError:
            print(f"错误：图片文件未找到 - {image_path}")
            raise
        except Exception as e:
            print(f"错误：编码图片时出错 - {e}")
            raise

    def _extract_json_from_output(self, output):
        """从模型输出中提取最后一个有效的 JSON 部分"""
        if not output:
            raise ValueError("模型输出为空")

        # 优先匹配 ```json ... ``` 块
        pattern = r'```json\s*([\s\S]*?)\s*```'
        matches = re.findall(pattern, output)
        if matches:
            json_str = matches[-1].strip()  # 取最后一个匹配项并去除首尾空白
            try:
                return json.loads(json_str)
            except json.JSONDecodeError as e:
                print(f"警告：提取的```json```块无法解析: {e}. 输出内容: {json_str}")
                # 如果解析失败，继续尝试其他方法

        # 尝试匹配独立的 JSON 对象
        json_pattern = r'\{[\s\S]*\}$'  # 匹配从 { 开始到 } 结束的完整对象
        json_matches = re.findall(json_pattern, output, re.MULTILINE)
        if json_matches:
            for json_str in reversed(json_matches):
                cleaned_json_str = json_str.strip()
                # 清理多余的换行符和制表符
                cleaned_json_str = ''.join(cleaned_json_str.splitlines())
                cleaned_json_str = re.sub(r'\s+', ' ', cleaned_json_str)
                try:
                    if cleaned_json_str.startswith('{') and cleaned_json_str.endswith('}'):
                        return json.loads(cleaned_json_str)
                except json.JSONDecodeError as e:
                    print(f"警告：提取的 JSON 对象无法解析: {e}. 输出内容: {cleaned_json_str}")
                    continue

        print("错误：在模型输出中未找到有效的 JSON 结构。输出内容:", output)
        return 0  # 返回 0 表示未找到有效 JSON


    def _extract_uav_positions(self, json_data):
        """从 JSON 数据中提取无人机坐标列表 (保持不变)"""
        if isinstance(json_data, dict) and "uav_position" in json_data:
            if isinstance(json_data["uav_position"], list):
                 return json_data["uav_position"]
            else:
                 raise ValueError("JSON 结构错误: 'uav_position' 的值不是列表")
        elif isinstance(json_data, list):
             if all(isinstance(item, dict) and 'uav_id' in item for item in json_data):
                 return json_data
             else:
                 raise ValueError("JSON 结构错误: 列表内容格式不符合预期的无人机位置结构")

        raise ValueError("无效的 JSON 结构: 找不到 'uav_position' 键或数据不是预期的列表格式")

    def _process_model_output(self, raw_output):
        """处理大模型返回的原始输出，转换为标准格式"""
        try:
            # 第一步：清理可能的Markdown代码块标记
            cleaned_output = raw_output.strip()
            if cleaned_output.startswith('```json'):
                cleaned_output = cleaned_output[7:]  # 去除前导标记
            if cleaned_output.endswith('```'):
                cleaned_output = cleaned_output[:-3]  # 去除尾部标记
            cleaned_output = cleaned_output.strip()

            # 第二步：尝试解析JSON
            try:
                parsed_data = json.loads(cleaned_output)
            except json.JSONDecodeError as e:
                # 处理可能的格式错误（如单引号）
                cleaned_output = cleaned_output.replace("'", '"')
                parsed_data = json.loads(cleaned_output)

            # 第三步：验证必需字段
            required_keys = {'V2I_allocation', 'V2U_allocation'}
            if not all(k in parsed_data for k in required_keys):
                raise ValueError("API返回缺少必需字段")

            return parsed_data

        except Exception as e:
            print(f"处理模型输出失败: {e}\n原始输出:\n{raw_output}")
            return None

    def _process_power_output(self, raw_output):
        """
        处理功率分配输出，包括JSON解析和功率矩阵转换

        参数:
            raw_output (str): 模型输出的原始字符串

        返回:
            numpy.ndarray: 处理后的功率矩阵(50,2)，单位为dBm
        """
        # 首先使用现有的_process_model_output方法解析JSON
        # json_output = self._extract_json_from_output(raw_output)
        parsed_data = self._process_model_output(raw_output)
        if parsed_data is None:
            # 如果解析失败，返回一个安全的默认功率矩阵
            power_matrix = np.zeros((50, 2))
            power_matrix[:, 0] = 23.0  # V2I默认值
            power_matrix[:, 1] = 15.0  # V2U默认值
            return power_matrix

        # 初始化功率矩阵 (50辆车, 2种功率: V2I和V2U)
        power_matrix = np.zeros((50, 2))

        # 处理V2I功率分配
        v2i_powers = {}
        for item in parsed_data.get('V2I_allocation', []):
            try:
                veh_id = int(item['veh_id'])
                power_dBm = float(item['power_dBm'])
                # 确保功率在合理范围内[9,23]
                power_dBm = max(9.0, min(23.0, power_dBm))
                v2i_powers[veh_id] = power_dBm
            except (KeyError, ValueError) as e:
                print(f"警告：无效的V2I功率数据: {item}, 错误: {e}")

        # 处理V2U功率分配
        v2u_powers = {}
        for item in parsed_data.get('V2U_allocation', []):
            try:
                veh_id = int(item['veh_id'])
                power_dBm = float(item['power_dBm'])
                # 确保功率在合理范围内[9,23]
                power_dBm = max(9.0, min(23.0, power_dBm))
                # 如果有多个V2U链路，取功率最大的一个
                if veh_id not in v2u_powers or power_dBm > v2u_powers[veh_id]:
                    v2u_powers[veh_id] = power_dBm
            except (KeyError, ValueError) as e:
                print(f"警告：无效的V2U功率数据: {item}, 错误: {e}")

        # 填充功率矩阵
        for veh_id in range(50):
            # V2I功率 (第一列)
            if veh_id in v2i_powers:
                power_matrix[veh_id, 0] = v2i_powers[veh_id]
            else:
                # 缺失的V2I功率用23dBm补全
                power_matrix[veh_id, 0] = 23.0

            # V2U功率 (第二列)
            if veh_id in v2u_powers:
                power_matrix[veh_id, 1] = v2u_powers[veh_id]
            else:
                # 没有V2U链路的车辆使用15dBm
                power_matrix[veh_id, 1] = 15.0

        # 将dBm转换为线性值 (W)
        linear_power_matrix = 10 ** (power_matrix / 10) / 1000

        return linear_power_matrix

    def update_uav_position(self, image_path, iteration, current_uav_positions):
        """
        更新无人机位置，基于图片信息调整坐标。

        参数:
            image_path (str): 本地图片路径 (应位于 self.image_input_dir 下)。
            iteration (int): 当前迭代次数，0 表示使用初始坐标。
            current_uav_positions (dict): 当前无人机位置，格式为 {"uav_position": [{"uav_id": "编号", "x": "x坐标", "y": "y坐标", "z": "z坐标"}, ...]}

        返回:
            tuple: (原始输出, 处理后的 JSON 字符串) 或 (None, None) 如果出错。
        """
        if iteration < 0:
            raise ValueError("迭代次数不能为负数")

        # 设置历史数据目录
        self.history_dir = os.path.join(self.image_input_dir, "history_data")
        os.makedirs(self.history_dir, exist_ok=True)

        # 检查图片是否存在并编码
        if not os.path.exists(image_path):
            print(f"错误：找不到输入的图片文件 {image_path}。请确保图片在 '{self.image_input_dir}' 目录下。")
            return None, None
        try:
            base64_image = self._encode_image(image_path)
            image_url = f"data:image/png;base64,{base64_image}"
        except Exception as e:
            print(f"错误：编码图片 {image_path} 时出错: {e}")
            return None, None

        # 加载历史数据作为提示的一部分，使用 deque 管理最近 10 次历史
        history_prompt = ""
        history_files = sorted(
            [f for f in os.listdir(self.history_dir) if f.startswith("iteration_") and f.endswith(".json")])
        max_history = 2  # 保留最近 10 次

        if history_files:
            recent_files = history_files[-max_history:]  # 只取最近 10 次
            history_prompt = "\n### 历史数据：\n"
            for file in recent_files:
                with open(os.path.join(self.history_dir, file), 'r', encoding='utf-8') as f:
                    history_data = json.load(f)
                    iter_num = int(file.split("_")[1].split(".")[0])
                    history_prompt += f"**迭代 {iter_num}**:\n"
                    history_prompt += f"- 输入坐标: {json.dumps(history_data['input']['current_uav_positions'], ensure_ascii=False)}\n"
                    history_prompt += f"- 输出坐标: {history_data['output']}\n\n"

        # 输出格式和 Prompt 模板
        output_format = """
        {
          "uav_positions": [
            {"uav_id": "无人机编号", "x": "x'坐标", "y": "y'坐标", "z": "z'坐标"},
            ...
          ]
        }
        """
        prompt_template = f"""
        你是一个无人机飞行动作规划师，需要调整五架无人机的坐标以优化车辆覆盖。当前交通场景通过图片展示，包含若干车辆和五架无人机，目标是最大化覆盖的车辆总数，优先覆盖颜色深的车辆（颜色越深表示覆盖需求越高），必要时可放弃颜色浅的车辆，直接给出近似解。以下是环境信息和调整规则：

        ### 环境信息：
        - **无人机数量**：5架，编号为 0, 1, 2, 3, 4。
        - **无人机当前坐标**：格式为 ["uav_id": "编号", "x": "x坐标", "y": "y坐标", "z": "z坐标"]，单位为米。这些是本次调整的起点。
        - **可运动范围**：每个无人机的新坐标 (x', y') 必须在当前坐标 (x, y) 的矩形范围内，即 x' ∈ [x-12, x+12]，y' ∈ [y-12, y+12]，且 0 ≤ x' ≤ 300，0 ≤ y' ≤ 300（场景边界）。
        - **覆盖范围**：覆盖半径与高度 z 有关，关系为 coverage_radius = z * tan(42.44°)，单位为米。
        - **高度范围**：z ∈ [50, 100] 米，且 z' 必须满足 z-10 ≤ z' ≤ z+10（每次调整高度变化不超过 10 米）。
        - **图片内容**：
          - 黑色圆点：无人机位置，标有编号。
          - 紫色范围：无人机可运动范围（矩形，边长 24m，以初始位置为中心）。
          - 深灰色范围：无人机当前覆盖范围（圆形，半径 = z * tan(42.44°)）。
          - 蓝色圆点：已覆盖车辆。
          - 红色圆点：未覆盖车辆，颜色越深表示覆盖需求越高。

        ### 调整规则：
        1. **覆盖判定**：车辆 (x_v, y_v) 在无人机 (x', y') 的覆盖范围内，当 √((x_v - x')^2 + (y_v - y')^2) ≤ z' * tan(42.44°)。
        2. **优化目标**：
           - 最大化被覆盖的车辆总数，优先覆盖红色且颜色深的车辆。
           - 若当前覆盖范围已足够大，可适当降低 z 以减少能耗；若升高 z 可覆盖更多高优先级车辆，则可尝试升高。
        3. **约束**：
           - 每个无人机的新坐标 (x', y', z') 必须满足：
             - x' ∈ [x-12, x+12]，y' ∈ [y-12, y+12]，且 0 ≤ x' ≤ 300，0 ≤ y' ≤ 300。
             - 50 ≤ z' ≤ 100，且 z-10 ≤ z' ≤ z+10。
           - 无人机之间无重叠或碰撞要求，但应尽量分散以覆盖更多区域。

        ### 输入数据：
        - **无人机当前坐标（本次调整的起点）**：{current_uav_positions}

        ### 输出格式：
        严格遵守后面的文字!!![仅返回调整后的五个无人机坐标，严格遵循以下嵌套JSON格式，不含多余符号或文字]：
        {output_format}
        """

        max_retries = 3  # 最大重试次数
        for attempt in range(max_retries):
            try:
                print(f"调用 API 获取迭代 {iteration} 的无人机位置（尝试 {attempt + 1}/{max_retries}）...")
                completion = self.client_aliyun.chat.completions.create(
                    model="qwen2.5-vl-72b-instruct",
                    messages=[
                        {"role": "system", "content": "你是一个专注于无人机位置优化的助手。"},
                        {"role": "user", "content": [
                            {"type": "text", "text": prompt_template},
                            {"type": "image_url", "image_url": {"url": image_url}}
                        ]}
                    ],
                    max_tokens=1900,
                    temperature=0.6
                )
                raw_output = completion.choices[0].message.content
                print(f"API 调用成功，正在处理迭代 {iteration} 的输出...")
                print('raw_output', raw_output)
                JSON_output = self._extract_json_from_output(raw_output)
                print('JSON_output', JSON_output)

                if JSON_output is None or JSON_output == 0:  # 如果没有解析到 JSON
                    if attempt < max_retries - 1:  # 还有重试机会
                        print(f"警告：未解析到有效 JSON，重新尝试（剩余 {max_retries - 1 - attempt} 次）...")
                        continue  # 跳过本次循环，重新调用 API
                    else:
                        print(f"错误：多次尝试后仍未解析到有效 JSON，放弃本次迭代。")
                        return None, None  # 放弃，返回 None

                processed_output_json_str = self._process_model_output2(JSON_output)
                print('processed_output_json_str', processed_output_json_str)

                # 将 current_uav_positions 转换为 JSON 格式
                if isinstance(current_uav_positions, (np.ndarray, list)):
                    current_uav_positions_json = {
                        "uav_position": [
                            {"uav_id": str(i), "x": str(float(pos[0])), "y": str(float(pos[1])),
                             "z": str(float(pos[2]))}
                            for i, pos in enumerate(current_uav_positions)
                        ]
                    }
                else:
                    current_uav_positions_json = current_uav_positions

                # 保存历史数据（只在成功解析 JSON 时保存）
                history_data = {
                    "input": {
                        "current_uav_positions": current_uav_positions_json,
                    },
                    "output": processed_output_json_str if processed_output_json_str else None
                }
                history_file = os.path.join(self.history_dir, f"iteration_{iteration}.json")

                # 管理历史文件，保持最近 10 次
                all_files = sorted(
                    [f for f in os.listdir(self.history_dir) if f.startswith("iteration_") and f.endswith(".json")])
                if len(all_files) >= max_history:
                    # 删除最旧的文件
                    oldest_file = all_files[0]
                    os.remove(os.path.join(self.history_dir, oldest_file))
                    print(f"已删除最旧历史文件：{oldest_file}")

                with open(history_file, 'w', encoding='utf-8') as f:
                    json.dump(history_data, f, ensure_ascii=False, indent=2)
                print(f"历史数据已保存到 {history_file}")

                return raw_output, processed_output_json_str

            except Exception as e:
                print(f"API 调用或处理时失败 (迭代 {iteration}, 尝试 {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    print(f"重新尝试（剩余 {max_retries - 1 - attempt} 次）...")
                    continue
                else:
                    print(f"错误：达到最大重试次数，放弃本次迭代。")
                    return None, None

        return None, None  # 如果所有尝试都失败

    def _process_model_output2(self, raw_output):
        """
        处理大模型返回的原始输出，转换为标准格式并提取无人机位置。

        参数:
            raw_output: 大模型的原始输出，可以是字符串或字典

        返回:
            str: 处理后的 JSON 字符串，包含 uav_position 和 uav_positions（可选）
                 如果处理失败，返回 None
        """
        try:
            # 第一步：将输入转换为字典
            if isinstance(raw_output, str):
                # 如果是字符串，尝试解析为字典
                cleaned_output = raw_output.strip()
                # 移除可能的 Markdown 标记
                if cleaned_output.startswith('```json'):
                    cleaned_output = cleaned_output[7:]
                if cleaned_output.endswith('```'):
                    cleaned_output = cleaned_output[:-3]
                cleaned_output = cleaned_output.strip()
                try:
                    parsed_data = json.loads(cleaned_output)
                except json.JSONDecodeError:
                    # 处理单引号或格式问题
                    cleaned_output = cleaned_output.replace("'", '"')
                    parsed_data = json.loads(cleaned_output)
            elif isinstance(raw_output, dict):
                # 如果已经是字典，直接使用
                parsed_data = raw_output
            else:
                raise ValueError(f"不支持的输入类型: {type(raw_output)}")

            # 第二步：验证必需字段
            if 'uav_positions' not in parsed_data:
                raise ValueError("输入数据中缺少 'uav_positions' 字段")

            # 第三步：验证无人机数量并提取位置
            uav_list = parsed_data['uav_positions']
            if len(uav_list) != 5:
                raise ValueError(f"无人机数量不匹配：预期 {5}，实际 {len(uav_list)}")

            # 第四步：转换为 NumPy 数组并添加到输出
            uav_positions = np.zeros((5, 3))
            for i, uav in enumerate(uav_list):
                uav_positions[i, 0] = float(uav['x'])
                uav_positions[i, 1] = float(uav['y'])
                uav_positions[i, 2] = float(uav['z'])
            parsed_data['uav_positions'] = uav_positions.tolist()  # 转换为列表以兼容 JSON

            # 第五步：返回 JSON 字符串
            return json.dumps(parsed_data, ensure_ascii=False)

        except Exception as e:
            print(f"处理模型输出失败: {e}\n原始输出:\n{raw_output}")
            return None

    def allocate_power(self, prompt2_data):
        """
        为 V2I 和 V2U 链路分配发射功率。(保持不变，不保存文件)

        参数:
            prompt2_data (dict): 包含 'v2u_links' 和 'link_data' 的字典。

        返回:
            tuple: (原始输出, 处理后的 JSON 字符串) 或 (None, None) 如果出错。
        """
        file_path = os.path.join("prompt_2_input", "prompt2_example.json")

        # 读取 JSON 文件
        with open(file_path, "r", encoding="utf-8") as f:
            prompt2_example = json.load(f)

        if not isinstance(prompt2_data, dict) or 'v2u_links' not in prompt2_data or 'link_data' not in prompt2_data:
             print("错误：allocate_power 的输入数据格式不正确，需要包含 'v2u_links' 和 'link_data' 键。")
             return None, None

        output_format = """
        {
          "V2I_allocation": [
            {"veh_id": 车辆编号, "power_dBm": 功率值},
            ...
          ],
          "V2U_allocation": [
            {"veh_id": 车辆编号, "uav_id": 无人机编号, "power_dBm": 功率值},
            ...
          ]
        }
        """

        prompt = f"""
        你是一个功率分配助手，需要为通信环境中的所有链路分配发射功率。当前环境包含50辆车、5架无人机和1座基站，所有车辆与基站之间存在V2I通信链路（50条），部分车辆与无人机之间存在V2U通信链路（0-50条），总链路数为50+num_v2u。

        输入数据包括：
        • v2u_links：V2U通信关系，嵌套列表格式，每个子列表为[车辆编号, 无人机编号]，表示V2U链路。
        • link_data：链路信息列表，形状为(链路数, 3)，每条链路的数据为[带宽_kHz, 平均信道衰落_dB, 对应车辆负载]：
        • 带宽_kHz：该链路分配的资源块数量×180kHz。
        • 平均信道衰落_dB：该链路分配的资源块的平均快衰落值和路径损耗值，越小（包括负值更负）表示信道质量越好。
        • 对应车辆负载：该链路所属车辆的负载，值为[0, 0.5, 1, 2]之一。
        • 前50条为V2I链路（按车辆编号0-49顺序），之后为V2U链路（按v2u_links顺序）。

        功率分配规则：
        1. 为每条链路分配发射功率（单位dBm，范围[9, 23]）：
        • 带宽越大（带宽_kHz越高）、平均衰落越小（信道质量越好）、车辆负载越低，发射功率越低。
        • 带宽越小（带宽_kHz越低）、平均衰落越大（信道质量越差）、车辆负载越高，发射功率越高。
        • 负载高的车辆需保证较高功率以满足传输速率和时延要求。负载低的车辆需要较低的发射功率降低能耗。因此决策的功率值应该有一个较大的波动区间。
        • 参考重要性计算方式90*(((1+load)**2 + loss/30))/bandwidth，重要性越大需要的发射功率越大，但并不绝对。

        输出格式：
        仅返回分配结果，严格遵循以下嵌套JSON格式，不含多余符号或文字，车辆id按序号输出：
        {output_format}
        以下是成功的示例：
        {json.dumps(prompt2_example, ensure_ascii=False, indent=2)}
        以下是本次决策的输入数据:
        {json.dumps(prompt2_data, ensure_ascii=False, indent=2)}
        """

        try:
            # print("调用 API 进行功率分配（流式模式）...")
            #
            # # 启用流式模式
            # completion = self.client_deepseek2.chat.completions.create(
            #     model="deepseek-chat",
            #     messages=[
            #         {"role": "system", "content": "你是一个精通无线通信功率分配的助手。"},
            #         {"role": "user", "content": prompt}
            #     ],
            #     max_tokens=8192,
            #     # extra_body={"enable_thinking": False},
            #     temperature=0.5,
            #     # stream=True  # 启用流式输出
            # )
            # raw_output = completion.choices[0].message.content
            # print("API 调用成功，正在处理功率分配输出...")
            # processed_output = self._process_power_output(raw_output)
            # return raw_output, processed_output
            print("调用 API 进行资源块分配（流式模式）...")

            # 启用流式模式
            completion = self.client_aliyun.chat.completions.create(
                model="qwen3-235b-a22b",
                messages=[
                    {"role": "system", "content": "你是一个精通无线通信资源块分配的助手。"},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=8196,
                extra_body={"enable_thinking": False},
                temperature=0.2,
                stream=True  # 关键修改：启用流式
            )

            # 逐步聚合流式响应
            raw_output = ""
            for chunk in completion:
                if chunk.choices and chunk.choices[0].delta.content:  # 检查是否有内容增量
                    chunk_content = chunk.choices[0].delta.content
                    raw_output += chunk_content
                    print(chunk_content, end="", flush=True)  # 实时打印输出（可选）

            print("\nAPI 调用成功，正在处理资源分配输出...")
            processed_output = self._process_power_output(raw_output)
            return raw_output, processed_output
        except Exception as e:
            print(f"API 调用失败 (功率分配): {e}")
            return None, None

    def allocate_resources(self, prompt1_data):
        """
        为负载为2的车辆的 V2I 和 V2U 链路分配资源块。(保持不变，不保存文件)

        参数:
            prompt1_data (dict): 包含相关数据的字典。

        返回:
            tuple: (原始输出, 处理后的 JSON 字符串) 或 (None, None) 如果出错。
        """
        # 设置文件路径
        file_path = os.path.join("prompt_1_input", "example.json")

        # 读取 JSON 文件
        with open(file_path, "r", encoding="utf-8") as f:
            prompt1_example = json.load(f)

        if not isinstance(prompt1_data, dict) or \
           'high_load_vehicles' not in prompt1_data or \
           'v2i_fast_fading' not in prompt1_data or \
           'v2u_links' not in prompt1_data or \
           'v2u_fast_fading' not in prompt1_data:
             print("错误：allocate_resources 的输入数据格式不正确或缺少必要的键。")
             return None, None

        output_format = """
        {
          "V2I_allocation": [
            {"veh_id": 车辆编号, "RBs": [{"timeslot": 时隙号, "rb_id": RB编号}, ...]},
            ...
          ],
          "V2U_allocation": [
            {"veh_id": 车辆编号, "uav_id": 无人机编号, "RBs": [{"timeslot": 时隙号, "rb_id": RB编号}, ...]},
            ...
          ]
        }
        """

        prompt = f"""
        你是一个资源分配助手，需要为通信环境中的部分链路分配资源块（RBs）。当前环境包含50辆车、5架无人机和1座基站，所有车辆与基站之间存在V2I通信链路，部分车辆与无人机之间存在V2U通信链路。总共有2个时隙和55个RBs，可用的（频率-时隙）资源块总数为2*55=110个，每个RB带宽为180kHz。当前任务只关注负载为2的车辆的资源分配，这些车辆的V2I链路和可能的V2U链路需要分配资源块。

        输入数据包括：
        - `high_load_vehicles`：车辆编号列表，仅提供负载为2的车辆编号。
        - `v2i_fast_fading`：V2I链路的快衰落，形状为(num_veh_load2, 55)，表示负载为2的车辆数乘以55个RB的信道衰落值（dB），值越小（包括负值更负），信道质量越好。此列表的顺序与`high_load_vehicles`列表中的车辆顺序一致。
        - `v2u_links`：V2U通信关系，嵌套列表格式，每个子列表为[车辆编号, 无人机编号]，仅包含负载为2的车辆的V2U链路。
        - `v2u_fast_fading`：V2U链路的快衰落，形状为(num_v2u_load2, 55)，表示负载为2的车辆的V2U链路数乘以55个RB的信道衰落值（dB）。此列表的顺序与`v2u_links`列表中链路的顺序一致。

        资源分配规则：
        1. 为 `high_load_vehicles` 列表中的每辆车的V2I链路分配<至少2个>、<最多3个>资源块。选择时应优先考虑110个可用资源块（2个时隙 x 55个RB）中对应该链路的 `v2i_fast_fading` 值最小的资源块。
        2. 对于 `v2u_links` 列表中的每条V2U链路，为其分配至少2个、最多3个资源块。选择时应优先考虑110个可用资源块中对应该链路的 `v2u_fast_fading` 值最小的资源块。
        3. 每个资源块（由时隙号和RB编号唯一确定）在所有分配中只能使用一次，确保资源块不被重复分配给不同的链路。
        4. 一个资源块（例如 RB_ID=10）可以在时隙 0 和时隙 1 分别分配给不同的链路，或者如果信道条件允许且规则满足，也可以分配给同一条链路。关键是 (timeslot, rb_id) 的组合是唯一的。

        输出格式：
        仅返回分配结果，严格遵循以下嵌套JSON格式，不含多余符号或文字。V2I部分按 `high_load_vehicles` 中的车辆顺序输出，V2U部分按 `v2u_links` 中的链路顺序输出。
        {output_format}

        以下是输入数据:
        {json.dumps(prompt1_data, ensure_ascii=False, indent=2)}
        以下是成功的示例：
        {json.dumps(prompt1_example, ensure_ascii=False, indent=2)}
        """

        try:
            print("调用 API 进行资源块分配（流式模式）...")

            # 启用流式模式
            completion = self.client_aliyun.chat.completions.create(
                model="qwen3-30b-a3b",
                messages=[
                    {"role": "system", "content": "你是一个精通无线通信资源块分配的助手。"},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=3072,
                extra_body={"enable_thinking": False},
                temperature=0.2,
                stream=True  # 关键修改：启用流式
            )

            # 逐步聚合流式响应
            raw_output = ""
            for chunk in completion:
                if chunk.choices and chunk.choices[0].delta.content:  # 检查是否有内容增量
                    chunk_content = chunk.choices[0].delta.content
                    raw_output += chunk_content
                    print(chunk_content, end="", flush=True)  # 实时打印输出（可选）

            print("\nAPI 调用成功，正在处理资源分配输出...")
            processed_output = self._process_model_output(raw_output)
            return raw_output, processed_output

        except Exception as e:
            print(f"API 调用失败 (资源分配): {e}")
            return None, None


# ==========================
# 主函数调用示例
# ==========================
if __name__ == "__main__":

    # !!! 重要：请替换为你自己的 API Key !!!
    API_KEY = "sk-xxxxxxx" # 在这里填入你的 API Key

    try:
        # 初始化时指定图片输入目录和总输出目录
        optimizer = CommunicationOptimizer(
            api_key=API_KEY,
            output_base_dir="llm_outputs",  # 新增：定义输出文件根目录
            image_input_dir="prompt_image")  # 新增：定义图片输入目录
    except ValueError as e:
        print(f"初始化错误: {e}")
        exit()

    # --- 1. 更新无人机位置 ---
    print("\n--- 任务 1: 更新无人机位置 ---")
    iteration_number = 1 # 假设这是第一次迭代
    # 图片文件名
    image_filename = f'snapshot_iter{iteration_number}.png'
    # 构建图片文件的完整输入路径 (使用在初始化时定义的 image_input_dir)
    image_input_path = os.path.join(optimizer.image_input_dir, image_filename)

    # 创建占位符图片 (如果不存在)
    if not os.path.exists(image_input_path):
        print(f"注意：图片文件 {image_input_path} 不存在，将创建占位符。")
        try:
             img = Image.new('RGB', (300, 300), color = 'grey') # 创建一个灰色背景图
             # 可以在图上画些东西模拟场景，但简单起见只创建背景
             img.save(image_input_path)
             print(f"已创建占位符图片: {image_input_path}")
        except Exception as e:
             print(f"创建占位符图片时出错: {e}。请确保文件存在或手动创建。")
             # 如果无法创建图片，后续调用会失败，这里可以选择退出或继续尝试
             # exit()

    # 调用更新函数，文件会被保存在 "llm_simulation_outputs/uav_positions" 目录下
    uav_raw, uav_processed = optimizer.update_uav_position(image_input_path, iteration_number)
    if uav_raw is not None:
        print(f"\n无人机位置原始输出（迭代 {iteration_number}）：")
        # print(uav_raw) # 可能很长
        print(f"\n调整后的无人机位置（迭代 {iteration_number}）：")
        print(uav_processed)
        # 确认文件保存位置
        expected_output_file = os.path.join(optimizer.uav_position_output_dir, f"uav_positions_iter{iteration_number}.json")
        if os.path.exists(expected_output_file) and "Warning: Could not save output to file." not in uav_processed :
             print(f"--- 输出已保存到: {expected_output_file} ---")
        elif "Error: Processed output" in uav_processed or "Warning: Could not save output to file." in uav_processed:
             print(f"--- 输出保存可能存在问题，请检查日志。 ---")

    else:
        print(f"\n未能完成无人机位置更新（迭代 {iteration_number}）。")


    # --- 2. 功率分配 ---
    print("\n--- 任务 2: 功率分配 ---")
    # (准备 prompt2_input 数据的逻辑保持不变)
    example_prompt2_data = {
        'v2u_links': [[1, 0], [3, 1], [45, 4]],
        'link_data': [
            [180*2, -85.5, 1.0], [180*1, -92.1, 0.5], [180*3, -78.0, 2.0],
            # ... (省略其他 V2I, 共50条)
            [180*1, -90.0, 0.0], # 假设这是第49条 V2I
            # --- V2U 数据开始 ---
            [180*2, -95.3, 1.0], # Veh 1 -> UAV 0
            [180*1, -101.2, 2.0], # Veh 3 -> UAV 1
            [180*3, -88.8, 0.5]  # Veh 45 -> UAV 4
        ]
    }
    power_raw, power_processed = optimizer.allocate_power(example_prompt2_data)
    if power_raw is not None:
        print(f"\n功率分配模型原始输出：")
        # print(power_raw)
        print(f"\n功率分配结果：")
        print(power_processed)
        # 如果需要，可以将 power_processed (JSON 字符串) 保存到文件
        # power_output_file = os.path.join(optimizer.power_output_dir, f"power_alloc_iter{iteration_number}.json")
        # try:
        #     with open(power_output_file, "w", encoding='utf-8') as f:
        #         f.write(power_processed)
        #     print(f"--- 功率分配结果已保存到: {power_output_file} ---")
        # except Exception as e:
        #     print(f"--- 保存功率分配结果时出错: {e} ---")
    else:
        print("\n未能完成功率分配。")


    # --- 3. 资源块分配 ---
    print("\n--- 任务 3: 资源块分配 ---")
    # (准备 prompt1_input 数据的逻辑保持不变)
    example_prompt1_data = {
        'high_load_vehicles': [2, 15, 33],
        'v2i_fast_fading': np.round(np.random.rand(3, 55) * -30 - 70, 4).tolist(),
        'v2u_links': [[2, 0], [33, 4]],
        'v2u_fast_fading': np.round(np.random.rand(2, 55) * -25 - 80, 4).tolist()
    }
    resource_raw, resource_processed = optimizer.allocate_resources(example_prompt1_data)
    if resource_raw is not None:
        print(f"\n资源分配模型原始输出：")
        # print(resource_raw)
        print(f"\n资源分配结果：")
        print(resource_processed)
        # 如果需要，可以将 resource_processed (JSON 字符串) 保存到文件
        # resource_output_file = os.path.join(optimizer.resource_output_dir, f"resource_alloc_iter{iteration_number}.json")
        # try:
        #     with open(resource_output_file, "w", encoding='utf-8') as f:
        #         f.write(resource_processed)
        #     print(f"--- 资源分配结果已保存到: {resource_output_file} ---")
        # except Exception as e:
        #     print(f"--- 保存资源分配结果时出错: {e} ---")
    else:
        print("\n未能完成资源块分配。")

    print("\n--- 所有任务执行完毕 ---")
