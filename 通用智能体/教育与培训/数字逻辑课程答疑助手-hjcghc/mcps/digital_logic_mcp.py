"""SSE MCP tools for truth tables and Boolean equivalence."""

import ast
import operator
import re
from itertools import product


MAX_VARIABLES = 6
MAX_EXPRESSION_LENGTH = 256
SERVER_PORT = 8765
VARIABLE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}")
EXPRESSION_CHARS = re.compile(r"[A-Za-z0-9_~&^|() \t]+")
BINARY_OPERATIONS = {
    ast.BitAnd: operator.and_,
    ast.BitXor: operator.xor,
    ast.BitOr: operator.or_,
}
ALLOWED_NODES = (ast.BinOp, ast.UnaryOp, ast.Invert, ast.Load, *BINARY_OPERATIONS)
SYNTAX_HELP = "请使用英文变量名、常量 0 和 1，以及 ~（非）、&（与）、^（异或）、|（或）和括号。"


def _parse_expression(source: str) -> tuple[ast.expr, set[str]]:
    if len(source) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"单个表达式最多 {MAX_EXPRESSION_LENGTH} 个字符。")
    expression = source.strip()
    if not EXPRESSION_CHARS.fullmatch(expression):
        raise ValueError(SYNTAX_HELP)
    try:
        tree = ast.parse(expression, mode="eval").body
    except SyntaxError as error:
        raise ValueError(f"表达式语法有误。{SYNTAX_HELP}") from error

    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if not VARIABLE_NAME.fullmatch(node.id):
                raise ValueError(f"变量名 {node.id} 的格式有误。")
            names.add(node.id)
        elif isinstance(node, ast.Constant):
            if type(node.value) is not int or node.value not in (0, 1):
                raise ValueError("表达式中的常量只支持 0 和 1。")
        elif not isinstance(node, ALLOWED_NODES):
            raise ValueError(SYNTAX_HELP)
    return tree, names


def _resolve_order(names: set[str], variable_order: list[str] | None) -> list[str]:
    order = sorted(names) if variable_order is None else variable_order
    if len(order) > MAX_VARIABLES:
        raise ValueError(f"最多支持 {MAX_VARIABLES} 个变量。")
    if any(not VARIABLE_NAME.fullmatch(name) for name in order):
        raise ValueError("变量名用英文字母开头，可包含数字和下划线，最长 32 个字符。")
    order_names = set(order)
    if len(order_names) != len(order):
        raise ValueError("变量顺序中有重复项。")
    missing_names = names - order_names
    if missing_names:
        raise ValueError(f"变量顺序中缺少 {', '.join(sorted(missing_names))}。")
    return order


def _evaluate(node: ast.expr, assignment: dict[str, int]) -> int:
    if isinstance(node, ast.Name):
        return assignment[node.id]
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp):
        return 1 - _evaluate(node.operand, assignment)
    if isinstance(node, ast.BinOp):
        operation = BINARY_OPERATIONS[type(node.op)]
        return operation(_evaluate(node.left, assignment), _evaluate(node.right, assignment))
    raise AssertionError("Unexpected node after expression validation")


def truth_table(
    expression: str, variable_order: list[str] | None = None
) -> dict[str, object]:
    """列出组合逻辑表达式的真值表和输出为 1 的最小项编号。

    expression 使用 ~（非）、&（与）、^（异或）、|（或）、括号和 0/1 常量。
    variable_order 可选，按最高位到最低位列变量，最多 6 个。省略时按变量名排序。
    返回的 rows 每行先列输入，最后一项是输出。
    """
    tree, names = _parse_expression(expression)
    order = _resolve_order(names, variable_order)
    rows = []
    minterms = []
    for index, bits in enumerate(product((0, 1), repeat=len(order))):
        output = _evaluate(tree, dict(zip(order, bits)))
        rows.append([*bits, output])
        if output == 1:
            minterms.append(index)
    return {"variable_order": order, "rows": rows, "minterms": minterms}


def check_equivalence(
    left: str, right: str, variable_order: list[str] | None = None
) -> dict[str, object]:
    """逐行比较两个组合逻辑表达式。不等价时返回第一个反例和两边输出。

    left 和 right 使用 ~（非）、&（与）、^（异或）、|（或）、括号和 0/1 常量。
    variable_order 可选，按最高位到最低位列出变量，需包含两边出现的变量。
    """
    left_tree, left_names = _parse_expression(left)
    right_tree, right_names = _parse_expression(right)
    order = _resolve_order(left_names | right_names, variable_order)
    for index, bits in enumerate(product((0, 1), repeat=len(order)), start=1):
        assignment = dict(zip(order, bits))
        left_output = _evaluate(left_tree, assignment)
        right_output = _evaluate(right_tree, assignment)
        if left_output != right_output:
            return {
                "equivalent": False,
                "variable_order": order,
                "checked_rows": index,
                "counterexample": {
                    "inputs": assignment,
                    "left_output": left_output,
                    "right_output": right_output,
                },
            }
    return {
        "equivalent": True,
        "variable_order": order,
        "checked_rows": 2 ** len(order),
        "counterexample": None,
    }


def build_server():
    from mcp.server.fastmcp import FastMCP
    from mcp.server.transport_security import TransportSecuritySettings

    server = FastMCP(
        "digital-logic",
        host="0.0.0.0",
        port=SERVER_PORT,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["127.0.0.1:*", "localhost:*", "host.docker.internal:*"],
        ),
    )
    server.add_tool(truth_table)
    server.add_tool(check_equivalence)
    return server


if __name__ == "__main__":
    build_server().run(transport="sse")
