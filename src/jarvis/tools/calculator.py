"""Tool: safe calculator. Language models often get arithmetic wrong; Python doesn't.

We never use eval() on text from the model, because eval runs ANY Python code.
Instead we parse the expression into a syntax tree (ast) and only allow numbers
and basic math operators.
"""

import ast
import math
import operator
from collections.abc import Callable

from jarvis.tools.base import Tool

_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCTIONS: dict[str, Callable[[float], float]] = {"sqrt": math.sqrt, "abs": abs}


def evaluate(expression: str) -> float:
    """Evaluate a math expression like '2 * (3 + 4) ** 2' or 'sqrt(16)'."""
    return _eval(ast.parse(expression, mode="eval").body)


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        right = _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _BINARY[type(node.op)](_eval(node.left), right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and len(node.args) == 1
    ):
        return _FUNCTIONS[node.func.id](_eval(node.args[0]))
    raise ValueError("only numbers, + - * / // % **, sqrt() and abs() are allowed")


def _calculate(expression: str) -> str:
    result = evaluate(expression)
    return str(int(result)) if float(result).is_integer() else f"{result:.6g}"


calculator_tool = Tool(
    name="calculate",
    description="Evaluate a math expression exactly. Use this for any arithmetic.",
    parameters={
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "e.g. '(25 * 4) / 3'"},
        },
        "required": ["expression"],
    },
    run=_calculate,
)
