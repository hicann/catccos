# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Lexical checks for ordinary Python with (without modifying Catlass)."""

from __future__ import annotations

import ast
import inspect
import linecache
import textwrap


def validate_scope(node: ast.With, error_type=ValueError):
    if len(node.items) != 1 or not isinstance(node.items[0].optional_vars, ast.Name):
        raise error_type("rma.batch requires one 'with ... as batch' binding")
    name = node.items[0].optional_vars.id

    class Check(ast.NodeVisitor):
        depth = 0

        def visit_Raise(self, child):
            raise error_type("raise is not supported inside an RMA batch")

        visit_Yield = visit_Raise
        visit_YieldFrom = visit_Raise
        visit_Await = visit_Raise
        visit_Try = visit_Raise

        def visit_Return(self, child):
            raise error_type("return cannot cross an RMA batch boundary")

        def visit_Break(self, child):
            if not self.depth:
                raise error_type("break cannot cross an RMA batch boundary")

        def visit_Continue(self, child):
            if not self.depth:
                raise error_type("continue cannot cross an RMA batch boundary")

        def visit_For(self, child):
            self.visit(child.iter)
            self.depth += 1
            for statement in child.body:
                self.visit(statement)
            self.depth -= 1
            for statement in child.orelse:
                self.visit(statement)

        def visit_While(self, child):
            self.visit(child.test)
            self.depth += 1
            for statement in child.body:
                self.visit(statement)
            self.depth -= 1
            for statement in child.orelse:
                self.visit(statement)

        def visit_Call(self, child):
            if (
                isinstance(child.func, ast.Attribute)
                and isinstance(child.func.value, ast.Name)
                and child.func.value.id == name
                and child.func.attr in ("put_nbi", "get_nbi")
            ):
                for arg in child.args:
                    self.visit(arg)
                for keyword in child.keywords:
                    self.visit(keyword.value)
            else:
                self.generic_visit(child)

        def visit_Name(self, child):
            if child.id == name:
                raise error_type("RMA batch handle cannot escape or be reassigned")

        def visit_FunctionDef(self, child):
            raise error_type("nested functions are not supported inside an RMA batch")

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef
        visit_Lambda = visit_FunctionDef

    visitor = Check()
    for child in node.body:
        visitor.visit(child)


def validate_caller_scope(error_type):
    frame = inspect.currentframe()
    try:
        # Skip this helper and the context manager's __enter__ frame.
        frame = frame.f_back.f_back
        source = "".join(linecache.getlines(frame.f_code.co_filename))
        candidates = [
            node
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.With)
            and node.lineno <= frame.f_lineno <= node.end_lineno
        ]
        if not candidates:
            raise error_type("RMA batch requires inspectable lexical with source")
        validate_scope(
            min(candidates, key=lambda node: node.end_lineno - node.lineno), error_type
        )
    finally:
        del frame


def validate_kernel_batches(fn, batch_callable, error_type):
    """Validate original kernel/helper sources before compile/cache lookup.

    Resolve imports, module attributes, closure values and simple local aliases
    by identity. A guarded __enter__ also validates alternate staging paths.
    """
    seen = set()

    def visit_function(target):
        target = getattr(target, "fn", target)
        if id(target) in seen:
            return
        seen.add(id(target))
        if not inspect.isfunction(target):
            return
        try:
            lines, _ = inspect.getsourcelines(target)
            tree = ast.parse(textwrap.dedent("".join(lines)))
        except (OSError, TypeError, SyntaxError):
            # Source-less functions without batch remain compatible; a reached
            # batch still fails closed in its guarded __enter__.
            return
        env = dict(target.__globals__)
        closure = inspect.getclosurevars(target)
        env.update(closure.nonlocals)

        def resolve(node):
            if isinstance(node, ast.Name):
                return env.get(node.id)
            if isinstance(node, ast.Attribute):
                base = resolve(node.value)
                if base is not None:
                    return getattr(base, node.attr, None)
            return None

        # Local aliases are only used for source validation, never execution.
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                value = resolve(node.value)
                if value is not None:
                    for binding in node.targets:
                        if isinstance(binding, ast.Name):
                            env[binding.id] = value
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    expr = item.context_expr
                    if (
                        isinstance(expr, ast.Call)
                        and resolve(expr.func) is batch_callable
                    ):
                        validate_scope(node, error_type)
                        binding = node.items[0].optional_vars.id
                        scopes = [
                            scope
                            for scope in ast.walk(tree)
                            if isinstance(scope, ast.With)
                            and len(scope.items) == 1
                            and isinstance(scope.items[0].optional_vars, ast.Name)
                            and scope.items[0].optional_vars.id == binding
                        ]
                        for use in ast.walk(tree):
                            if (
                                isinstance(use, ast.Name)
                                and isinstance(use.ctx, ast.Load)
                                and use.id == binding
                                and getattr(use, "lineno", 0) > node.end_lineno
                                and not any(
                                    scope.lineno <= use.lineno <= scope.end_lineno
                                    for scope in scopes
                                )
                            ):
                                raise error_type(
                                    "RMA batch handle cannot be used outside its lexical scope"
                                )
            if isinstance(node, ast.Call):
                called = resolve(node.func)
                underlying = getattr(called, "fn", called)
                if (
                    inspect.isfunction(underlying)
                    and underlying is not batch_callable
                    and (
                        hasattr(called, "fn")
                        or underlying.__module__ == target.__module__
                    )
                ):
                    visit_function(called)

    visit_function(fn)
