from typing import List, Optional
from symbol_table import SymbolTable
from lexer import ZaraLexer
from parser_rd import (
    ASTNode, Program, VarDecl, FuncDecl, ClassDecl,
    AssignStmt, IfStmt, DoWhileStmt, ForStmt, ReturnStmt,
    ExprStmt, BinaryOp, Literal, Identifier, CallExpr, MemberAccess,
    RecursiveDescentParser
)


class SemanticError(Exception):
    pass


class SemanticAnalyzer:
    def __init__(self):
        self.symtab = SymbolTable()
        self.errors: List[str] = []
        self.current_function_return_type: Optional[str] = None
        self.class_tables: dict = {}  # class_name -> {'parent': str|None, 'members': dict}

    def error(self, msg: str):
        self.errors.append(f"Semantic Error: {msg}")

    def analyze(self, program: Program) -> bool:
        for stmt in program.statements:
            self.visit(stmt)
        return len(self.errors) == 0

    def visit(self, node: ASTNode) -> Optional[str]:
        method_name = f"visit_{type(node).__name__}"
        visitor = getattr(self, method_name, self.generic_visit)
        return visitor(node)

    def generic_visit(self, node: ASTNode):
        raise NotImplementedError(f"No semantic visitor for {type(node).__name__}")

    # --- Declarations ---
    def visit_VarDecl(self, node: VarDecl) -> str:
        try:
            if node.var_type == "array":
                if node.size is None or node.size <= 0:
                    self.error(f"Array '{node.name}' must have a positive integer size.")
                self.symtab.add_symbol(
                    node.name, "array", kind="variable",
                    element_type=node.element_type, size=node.size
                )
            elif node.var_type == "stack":
                self.symtab.add_symbol(
                    node.name, "stack", kind="variable",
                    element_type=node.element_type
                )
            else:
                init_type = None
                if node.initializer is not None:
                    init_type = self.visit(node.initializer)
                    if not self._is_compatible(node.var_type, init_type):
                        self.error(
                            f"Cannot initialize variable '{node.name}' of type '{node.var_type}' with '{init_type}'."
                        )
                self.symtab.add_symbol(node.name, node.var_type, kind="variable")
        except ValueError as e:
            self.errors.append(str(e))
        return node.var_type

    def visit_FuncDecl(self, node: FuncDecl) -> str:
        # Store params as [(name, type)] for SymbolTable consistency
        formatted_params = [(p_name, p_type) for p_type, p_name in node.params]
        try:
            self.symtab.add_symbol(
                node.name, "func", kind="function",
                return_type=node.return_type, params=formatted_params
            )
        except ValueError as e:
            self.errors.append(str(e))

        self.symtab.enter_scope(f"func:{node.name}")
        prev_ret = self.current_function_return_type
        self.current_function_return_type = node.return_type

        for p_type, p_name in node.params:
            try:
                self.symtab.add_symbol(p_name, p_type, kind="parameter")
            except ValueError as e:
                self.errors.append(str(e))

        for stmt in node.body:
            self.visit(stmt)

        self.current_function_return_type = prev_ret
        self.symtab.exit_scope()
        return node.return_type

    def visit_ClassDecl(self, node: ClassDecl) -> str:
        if node.parent and node.parent not in self.class_tables:
            self.error(f"Class '{node.name}' inherits from undeclared class '{node.parent}'.")

        try:
            self.symtab.add_symbol(node.name, node.name, kind="class")
        except ValueError as e:
            self.errors.append(str(e))

        self.class_tables[node.name] = {"parent": node.parent, "members": {}}
        self.symtab.enter_scope(f"class:{node.name}")

        # Inherit parent members into class scope lookup table
        if node.parent and node.parent in self.class_tables:
            for m_name, m_info in self.class_tables[node.parent]["members"].items():
                self.class_tables[node.name]["members"][m_name] = m_info

        for member in node.members:
            if isinstance(member, VarDecl):
                self.visit_VarDecl(member)
                self.class_tables[node.name]["members"][member.name] = ("field", member.var_type)
            elif isinstance(member, FuncDecl):
                self.visit_FuncDecl(member)
                self.class_tables[node.name]["members"][member.name] = (
                    "method", member.return_type, member.params
                )

        self.symtab.exit_scope()
        return node.name

    # --- Statements ---
    def visit_AssignStmt(self, node: AssignStmt):
        sym = self.symtab.retrieve_symbol(node.target)
        if not sym:
            self.error(f"Assignment to undeclared variable '{node.target}'.")
            return
        val_type = self.visit(node.value)
        if not self._is_compatible(sym.symbol_type, val_type):
            self.error(f"Type mismatch in assignment to '{node.target}': expected '{sym.symbol_type}', got '{val_type}'.")

    def visit_IfStmt(self, node: IfStmt):
        cond_type = self.visit(node.condition)
        if cond_type not in ("int", "bool"):
            self.error(f"If condition must evaluate to boolean/int, got '{cond_type}'.")

        self.symtab.enter_scope("if_then")
        for stmt in node.then_branch:
            self.visit(stmt)
        self.symtab.exit_scope()

        if node.else_branch:
            self.symtab.enter_scope("if_else")
            for stmt in node.else_branch:
                self.visit(stmt)
            self.symtab.exit_scope()

    def visit_DoWhileStmt(self, node: DoWhileStmt):
        self.symtab.enter_scope("do_while")
        for stmt in node.body:
            self.visit(stmt)
        self.symtab.exit_scope()

        cond_type = self.visit(node.condition)
        if cond_type not in ("int", "bool"):
            self.error(f"Do-while condition must evaluate to boolean/int, got '{cond_type}'.")

    def visit_ForStmt(self, node: ForStmt):
        self.symtab.enter_scope("for_loop")
        self.visit(node.init)
        cond_type = self.visit(node.condition)
        if cond_type not in ("int", "bool"):
            self.error(f"For-loop condition must evaluate to boolean/int, got '{cond_type}'.")
        self.visit(node.update)
        for stmt in node.body:
            self.visit(stmt)
        self.symtab.exit_scope()

    def visit_ReturnStmt(self, node: ReturnStmt):
        if self.current_function_return_type is None:
            self.error("'return' statement outside of function.")
            return
        ret_val_type = self.visit(node.value) if node.value else "void"
        if not self._is_compatible(self.current_function_return_type, ret_val_type):
            self.error(
                f"Return type mismatch: function expects '{self.current_function_return_type}', got '{ret_val_type}'."
            )

    def visit_ExprStmt(self, node: ExprStmt):
        self.visit(node.expr)

    # --- Expressions ---
    def visit_BinaryOp(self, node: BinaryOp) -> str:
        left_type = self.visit(node.left)
        right_type = self.visit(node.right)

        if left_type == "error" or right_type == "error":
            return "error"

        if node.op in ("*", "/", "-"):
            if left_type in ("int", "float") and right_type in ("int", "float"):
                return "float" if "float" in (left_type, right_type) else "int"
            self.error(f"Operator '{node.op}' requires numeric operands, got '{left_type}' and '{right_type}'.")
            return "error"

        if node.op == ">":
            if left_type in ("int", "float") and right_type in ("int", "float"):
                return "int"  # Zara represents booleans as int (1/0)
            self.error(f"Operator '>' requires numeric operands, got '{left_type}' and '{right_type}'.")
            return "error"

        if node.op == "==":
            if self._is_compatible(left_type, right_type) or self._is_compatible(right_type, left_type):
                return "int"
            self.error(f"Cannot compare incompatible types '{left_type}' and '{right_type}' with '=='.")
            return "error"

        return "error"

    def visit_Literal(self, node: Literal) -> str:
        return node.literal_type

    def visit_Identifier(self, node: Identifier) -> str:
        sym = self.symtab.retrieve_symbol(node.name)
        if not sym:
            self.error(f"Undeclared identifier '{node.name}'.")
            return "error"
        return sym.symbol_type

    def visit_MemberAccess(self, node: MemberAccess) -> str:
        obj_type = self.visit(node.obj)
        if obj_type == "error":
            return "error"

        # Built-in Stack & Array helper methods (e.g., s.push(x), s.pop(), arr.get(i), arr.set(i, v))
        if obj_type in ("stack", "array"):
            return f"{obj_type}.{node.member}"

        if obj_type not in self.class_tables:
            self.error(f"Cannot access member '{node.member}' on non-object type '{obj_type}'.")
            return "error"

        members = self.class_tables[obj_type]["members"]
        if node.member not in members:
            self.error(f"Class '{obj_type}' has no member '{node.member}'.")
            return "error"

        info = members[node.member]
        return info[1] if info[0] == "field" else f"method:{obj_type}.{node.member}"

    def visit_CallExpr(self, node: CallExpr) -> str:
        # Constructor call: new ClassName()
        if isinstance(node.callee, Identifier) and node.callee.name in self.class_tables:
            return node.callee.name

        # Stack & Array type-consistent operations: s.push(val), s.pop(), arr.set(idx, val), arr.get(idx)
        if isinstance(node.callee, MemberAccess) and isinstance(node.callee.obj, Identifier):
            sym = self.symtab.retrieve_symbol(node.callee.obj.name)
            if sym and sym.symbol_type == "stack":
                if node.callee.member == "push":
                    if len(node.args) != 1:
                        self.error(f"Stack '{sym.name}.push()' expects 1 argument, got {len(node.args)}.")
                        return "error"
                    arg_t = self.visit(node.args[0])
                    if not self._is_compatible(sym.element_type, arg_t):
                        self.error(
                            f"Stack '{sym.name}' holds '{sym.element_type}', cannot push '{arg_t}'."
                        )
                    return "void"
                elif node.callee.member == "pop":
                    if len(node.args) != 0:
                        self.error(f"Stack '{sym.name}.pop()' takes 0 arguments.")
                    return sym.element_type
                else:
                    self.error(f"Unknown stack method '{node.callee.member}'.")
                    return "error"

            if sym and sym.symbol_type == "array":
                if node.callee.member == "set":
                    if len(node.args) != 2:
                        self.error(f"Array '{sym.name}.set(index, value)' expects 2 arguments.")
                        return "error"
                    idx_t = self.visit(node.args[0])
                    val_t = self.visit(node.args[1])
                    if idx_t != "int":
                        self.error(f"Array index for '{sym.name}' must be 'int', got '{idx_t}'.")
                    if not self._is_compatible(sym.element_type, val_t):
                        self.error(
                            f"Array '{sym.name}' holds '{sym.element_type}', cannot store '{val_t}'."
                        )
                    return "void"
                elif node.callee.member == "get":
                    if len(node.args) != 1:
                        self.error(f"Array '{sym.name}.get(index)' expects 1 argument.")
                        return "error"
                    idx_t = self.visit(node.args[0])
                    if idx_t != "int":
                        self.error(f"Array index for '{sym.name}' must be 'int', got '{idx_t}'.")
                    return sym.element_type

        # Method call on object: obj.method(args)
        if isinstance(node.callee, MemberAccess):
            obj_type = self.visit(node.callee.obj)
            if obj_type in self.class_tables:
                member = self.class_tables[obj_type]["members"].get(node.callee.member)
                if not member or member[0] != "method":
                    self.error(f"'{node.callee.member}' is not a valid method on '{obj_type}'.")
                    return "error"
                _, ret_type, params = member
                self._check_call_args(node.callee.member, params, node.args)
                return ret_type

        # Standard function call: foo(args)
        if isinstance(node.callee, Identifier):
            sym = self.symtab.retrieve_symbol(node.callee.name)
            if not sym or sym.kind != "function":
                self.error(f"Call to undeclared function '{node.callee.name}'.")
                return "error"
            # sym.params is [(p_name, p_type)], convert to [(p_type, p_name)]
            expected = [(p_type, p_name) for p_name, p_type in sym.params]
            self._check_call_args(node.callee.name, expected, node.args)
            return sym.return_type

        self.error("Invalid call target.")
        return "error"

    def _check_call_args(self, func_name: str, expected_params: list, args: List[ASTNode]):
        if len(args) != len(expected_params):
            self.error(f"Function '{func_name}' expects {len(expected_params)} args, got {len(args)}.")
            return
        for idx, ((exp_type, p_name), arg_node) in enumerate(zip(expected_params, args)):
            arg_type = self.visit(arg_node)
            if not self._is_compatible(exp_type, arg_type):
                self.error(
                    f"Argument {idx + 1} ('{p_name}') of '{func_name}' expects '{exp_type}', got '{arg_type}'."
                )

    def _is_compatible(self, target_type: str, source_type: str) -> bool:
        if target_type == source_type:
            return True
        if target_type == "float" and source_type == "int":
            return True  # Implicit widening int -> float
        return False


# --- Demonstration with Valid and Invalid Semantic Programs ---
if __name__ == "__main__":
    valid_zara = """
    func float calculate(int count, float base) {
        array nums[3] of int;
        stack tags of string;
        nums.set(0, 42);
        tags.push("v1");
        float total = base * count - nums.get(0);
        return total;
    }
    float ans = calculate(4, 10.5);
    """

    invalid_zara = """
    func int test_errors(int a) {
        int a = 5;                     // Duplicate declaration in same scope
        string text = "hello";
        int bad_math = text * 2;       // Invalid operator on string
        array scores[4] of int;
        scores.set("zero", 100);       // Non-integer array index
        scores.set(1, "wrong_type");   // Array element type mismatch
        stack history of int;
        history.push("not_an_int");    // Stack element type mismatch
        undeclared_var = 10;           // Undeclared identifier
        return "wrong_return_type";    // Return type mismatch
    }
    int wrong_args = test_errors(1, 2); // Wrong argument count
    """

    lexer = ZaraLexer()

    print("=== VALID PROGRAM SEMANTIC CHECK ===")
    toks, _ = lexer.tokenize(valid_zara)
    ast = RecursiveDescentParser(toks).parse()
    analyzer = SemanticAnalyzer()
    passed = analyzer.analyze(ast)
    print(f"Semantic Analysis Passed: {passed} (Errors: {len(analyzer.errors)})\n")

    print("=== INVALID PROGRAM SEMANTIC ERROR DETECTION ===")
    bad_toks, _ = lexer.tokenize(invalid_zara)
    bad_ast = RecursiveDescentParser(bad_toks).parse()
    bad_analyzer = SemanticAnalyzer()
    bad_analyzer.analyze(bad_ast)
    for err in bad_analyzer.errors:
        print(" •", err)