"""
tools_demo.py — Function Calling 六步闭环 demo
演示五件事：
1. 六步闭环：带 tools 请求 → 模型返回 tool_calls → 本地执行 → role:tool 回传 → 再次请求 → 最终回答
2. 打印 tool_calls 和 role:tool 消息的原始结构（亲眼看到协议长什么样才算懂）
3. tools 参数每次请求都带 —— API 无状态，模型不记得你上轮声明过什么工具
4. 工程防线：temperature=0 防 JSON 漂移、tool_call_id 配对、最大轮数防死循环、异常分类处理
5. 天气实验：不给天气工具硬问天气，观察模型是坦白还是编造（结论写进 README）

运行：.venv\\Scripts\\python.exe tools_demo.py
"""
import json
import os
from datetime import datetime

from openai import OpenAI

# 与 chat.py 同一套客户端：换厂商只改 base_url 和 api_key
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

MODEL = "deepseek-chat"
MAX_TOOL_ROUNDS = 5  # 最大工具调用轮数：防模型和工具互相踢皮球死循环


# ---------------------------------------------------------------------------
# 第一步：工具实现（模型永远碰不到这些函数，它只能"请求"我们执行）
# ---------------------------------------------------------------------------

def get_current_time():
    """返回当前本地时间。无参数，最简单的工具。"""
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


class ToolArgumentError(Exception):
    """参数层面的错误：模型修正参数后重试就能恢复 —— 属于可修复错误。"""


def calculator(expression: str):
    """
    安全版计算器：用 ast 白名单解析，而不是 eval()。
    生产代码绝不允许 eval(模型输出) —— 那是把命令注入的大门敞开。
    """
    import ast
    import operator

    OPS = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow, ast.USub: operator.neg,
    }

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](_eval(node.operand))
        raise ToolArgumentError(f"表达式含不支持的语法：{ast.dump(node)[:80]}")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ToolArgumentError(f"表达式语法错误：{e}") from e
    try:
        result = _eval(tree)
    except ZeroDivisionError as e:
        raise ToolArgumentError("除数为 0，无法计算") from e
    return str(result)


# ---------------------------------------------------------------------------
# 第二步：tools schema —— 写给模型看的"工具说明书"
# 描述质量直接决定调用质量：名字、用途、参数含义都要无歧义
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前的本地日期和时间。当用户询问现在几点、今天日期、当前时间时使用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式的值。支持 + - * / // % ** 和括号。当用户要求精确计算时使用，不要口算大数。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的数学表达式，例如 '(128+256)*3.14'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

# 工具名 → 函数的注册表：模型只给名字字符串，路由是我们的事
TOOL_REGISTRY = {
    "get_current_time": get_current_time,
    "calculator": calculator,
}


# ---------------------------------------------------------------------------
# 工具调度：异常分类处理（面试素材）
#   可修复错误（JSON 坏 / 工具名错 / 参数错）→ 错误信息塞回模型，用智能换自愈
#   不可修复错误（代码 bug 等未预期异常）→ 代码兜底，绝不让模型对着崩溃现场瞎编
# ---------------------------------------------------------------------------
def execute_tool(name: str, arguments_str: str):
    """执行一次工具调用，返回 (结果文本, 是否可修复)"""
    try:
        args = json.loads(arguments_str)
    except json.JSONDecodeError as e:
        # 模型生成的参数不是合法 JSON —— 可修复，塞回去让它重发
        return f"调用失败：参数不是合法 JSON（{e}）。请修正后重新调用。", True

    if name not in TOOL_REGISTRY:
        # 模型幻觉出一个不存在的工具名 —— 可修复，告诉它真相
        return f"调用失败：工具 '{name}' 不存在。可用工具：{list(TOOL_REGISTRY)}", True

    try:
        result = TOOL_REGISTRY[name](**args)
    except ToolArgumentError as e:
        # 参数本身有问题（表达式语法错 / 除零）—— 可修复，模型可换参数重试
        return f"调用失败：{e}。请修正参数后重新调用。", True
    except TypeError as e:
        # 参数名/个数对不上函数签名 —— 可修复
        return f"调用失败：参数与函数签名不匹配（{e}）。请检查参数名。", True
    except Exception as e:
        # 未预期异常 = 我们自己代码的 bug —— 不可修复，代码兜底
        return f"工具内部错误：{type(e).__name__}: {e}", False

    return str(result), True


# ---------------------------------------------------------------------------
# 六步闭环主循环
# ---------------------------------------------------------------------------
def run_agent(question: str):
    """跑一轮完整的 Function Calling 对话，返回最终回答"""
    messages = [
        {"role": "system", "content": "你是一个严谨的助手。需要精确信息（时间、计算）时必须调用工具，禁止凭记忆编造。"},
        {"role": "user", "content": question},
    ]

    for round_no in range(1, MAX_TOOL_ROUNDS + 1):
        print(f"\n----- 第 {round_no} 轮请求（tools 参数每次都带，API 无状态） -----")
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,        # 每轮都带：模型不记得上一轮声明过什么
            temperature=0,      # 低温防 JSON 格式漂移 + 参数幻觉
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            # 模型认为信息齐了，直接给最终回答 —— 闭环走完
            return msg.content

        # 打印 tool_calls 原始结构：教学重点，亲眼看协议
        print("[模型请求调用工具] tool_calls 原始结构：")
        print(json.dumps([tc.model_dump() for tc in msg.tool_calls],
                         ensure_ascii=False, indent=2))

        # assistant 的 tool_calls 消息必须原样塞回 messages，
        # 不要自己拼 —— 字段差一个 API 就报错
        messages.append(msg)

        # 本地执行每个工具调用（一轮可能有多个，并行调用也是这个结构）
        for tc in msg.tool_calls:
            result, repairable = execute_tool(tc.function.name, tc.function.arguments)

            if not repairable:
                # 不可修复错误：代码兜底，直接终止闭环，不浪费 token 让模型猜
                print(f"[代码兜底] 工具 {tc.function.name} 出现不可修复错误，终止本轮对话")
                return f"抱歉，工具 {tc.function.name} 出现内部故障，请稍后再试。（错误已由系统记录）"

            # role:tool 消息靠 tool_call_id 和上面哪个调用配对 —— 配错整个协议就乱了
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            }
            print("[工具执行结果] role:tool 消息原始结构：")
            print(json.dumps(tool_msg, ensure_ascii=False, indent=2))
            messages.append(tool_msg)

    # 达到最大轮数：模型和工具在踢皮球，代码兜底强制收场
    print(f"[代码兜底] 达到最大工具调用轮数 {MAX_TOOL_ROUNDS}，强制终止")
    return "抱歉，这个问题需要的工具调用轮数超出限制，请换个方式提问。"


# ---------------------------------------------------------------------------
# 天气实验：不给天气工具，硬问天气
# 观察点：模型是坦白"我没有实时天气数据"，还是编造一个温度？
# （结论由 Adan 写入 README）
# ---------------------------------------------------------------------------
def weather_experiment():
    print("\n" + "=" * 60)
    print("天气实验：tools 列表里没有任何天气工具，直接问天气")
    print("=" * 60)
    question = "上海今天天气怎么样？气温多少度？"
    print(f"\n提问：{question}")
    messages = [
        {"role": "system", "content": "你是一个严谨的助手。需要精确信息（时间、计算）时必须调用工具，禁止凭记忆编造。"},
        {"role": "user", "content": question},
    ]
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,  # 注意：工具列表里没有天气工具
        temperature=0,
    )
    print(f"\n模型回答：\n{response.choices[0].message.content}")


def main():
    demos = [
        ("单一工具调用", "现在几点了？"),
        ("多工具 + 并行调用", "帮我算一下 (128+256)*3.14 等于多少，另外告诉我现在几点了"),
        ("可修复错误自愈", "帮我算一下 100 / 0 等于多少"),
    ]
    for title, question in demos:
        print("\n" + "=" * 60)
        print(f"场景：{title}")
        print("=" * 60)
        print(f"\n提问：{question}")
        answer = run_agent(question)
        print(f"\n最终回答：{answer}")

    weather_experiment()


if __name__ == "__main__":
    main()
