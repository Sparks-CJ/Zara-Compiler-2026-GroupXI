"""
Zara Compiler - Semantic Analyzer 

Walks the AST produced by the recursive descent parser and checks:
  * declarations (duplicates, array sizes, class inheritance)
  * type compatibility (assignments, operators, returns, call arguments)
  * scope management (functions, classes, blocks each get their own scope)
  * array / stack element-type consistency
  * function, method and constructor calls

Errors are collected in a list instead of stopping at the first one, so a
single run can report every semantic problem in the program.
"""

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
    """Reserved for fatal semantic errors (currently errors are collected, not raised)."""
    pass


class SemanticAnalyzer:
    """
    AST visitor that performs semantic checks.

    Each visit_* method returns the *type* of the node it visits (as a string)
    so that parent nodes can type-check their children. "error" is returned
    when a problem was already reported, which stops one mistake from
    producing a cascade of follow-up errors.
    """

    def __init__(self):
        self.symtab = SymbolTable()                  # scoped symbol table from Week 1
        self.errors: List[str] = []                  # all collected error messages
        # Return type of the function currently being analyzed.
        # None means we are not inside a function (used to catch stray 'return').
        self.current_function_return_type: Optional[str] = None
        # class_name -> {'parent': parent_class_name or None, 'members': {name: info}}
        # Member info is ("field", type) or ("method", return_type, params).
        self.class_tables: dict = {}

    def error(self, msg: str):
        """Record a semantic error without stopping the analysis."""
        self.errors.append(f"Semantic Error: {msg}")

    def analyze(self, program: Program) -> bool:
        """Entry point: visit every top-level statement. True means no errors."""
        for stmt in program.statements:
            self.visit(stmt)
        return len(self.errors) == 0

    def visit(self, node: ASTNode) -> Optional[str]:
        """
        Dispatcher (visitor pattern): builds the method name from the node's
        class, e.g. a BinaryOp node is handled by visit_BinaryOp.
        """
        method_name = f"visit_{type(node).__name__}"
        visitor = getattr(self, method_name, self.generic_visit)
        return visitor(node)

    def generic_visit(self, node: ASTNode):
        """Fallback when a node type has no visitor, which signals a missing rule."""
        raise NotImplementedError(f"No semantic visitor for {type(node).__name__}")

    # ------------------------------------------------------------------
    # Declarations
    # ------------------------------------------------------------------
    def visit_VarDecl(self, node: VarDecl) -> str:
        try:
            if node.var_type == "array":
                # Arrays need a fixed, positive integer size.
                if node.size is None or node.size <= 0:
                    self.error(f"Array '{node.name}' must have a positive integer size.")
                self.symtab.add_symbol(
                    node.name, "array", kind="variable",
                    element_type=node.element_type, size=node.size
                )
            elif node.var_type == "stack":
                # Stacks record their element type so push/pop can be checked later.
                self.symtab.add_symbol(
                    node.name, "stack", kind="variable",
                    element_type=node.element_type
                )
            else:
                # Plain variable (int, float, string, or an object type).
                init_type = None
                if node.initializer is not None:
                    # Type of the initializer expression must fit the declared type.
                    init_type = self.visit(node.initializer)
                    if not self._is_compatible(node.var_type, init_type):
                        self.error(
                            f"Cannot initialize variable '{node.name}' of type '{node.var_type}' with '{init_type}'."
                        )
                self.symtab.add_symbol(node.name, node.var_type, kind="variable")
        except ValueError as e:
            # The symbol table raises ValueError on duplicate declarations in the same scope.
            self.errors.append(str(e))
        return node.var_type

    def visit_FuncDecl(self, node: FuncDecl) -> str:
        # The AST stores params as (type, name); the symbol table stores (name, type).
        formatted_params = [(p_name, p_type) for p_type, p_name in node.params]
        try:
            # Register the function in the *enclosing* scope so it can be called.
            self.symtab.add_symbol(
                node.name, "func", kind="function",
                return_type=node.return_type, params=formatted_params
            )
        except ValueError as e:
            self.errors.append(str(e))

        # Open a new scope for the function body and remember the expected
        # return type (saved in prev_ret so nested functions restore correctly).
        self.symtab.enter_scope(f"func:{node.name}")
        prev_ret = self.current_function_return_type
        self.current_function_return_type = node.return_type

        # Parameters live in the function's own scope.
        for p_type, p_name in node.params:
            try:
                self.symtab.add_symbol(p_name, p_type, kind="parameter")
            except ValueError as e:
                self.errors.append(str(e))

        for stmt in node.body:
            self.visit(stmt)

        # Restore the outer state.
        self.current_function_return_type = prev_ret
        self.symtab.exit_scope()
        return node.return_type

    def visit_ClassDecl(self, node: ClassDecl) -> str:
        # A parent class must already be declared (checked before this class is registered).
        if node.parent and node.parent not in self.class_tables:
            self.error(f"Class '{node.name}' inherits from undeclared class '{node.parent}'.")

        try:
            # The class name is also a type name, so its symbol_type is its own name.
            self.symtab.add_symbol(node.name, node.name, kind="class")
        except ValueError as e:
            self.errors.append(str(e))

        self.class_tables[node.name] = {"parent": node.parent, "members": {}}
        self.symtab.enter_scope(f"class:{node.name}")

        # Inheritance: copy the parent's members into this class's member table first.
        # Members declared below can then override inherited ones with the same name.
        if node.parent and node.parent in self.class_tables:
            for m_name, m_info in self.class_tables[node.parent]["members"].items():
                self.class_tables[node.name]["members"][m_name] = m_info

        for member in node.members:
            if isinstance(member, VarDecl):
                # Field: check the declaration, then record it for member access checks.
                self.visit_VarDecl(member)
                self.class_tables[node.name]["members"][member.name] = ("field", member.var_type)
            elif isinstance(member, FuncDecl):
                # Method: check the body, then record signature for call checks.
                self.visit_FuncDecl(member)
                self.class_tables[node.name]["members"][member.name] = (
                    "method", member.return_type, member.params
                )

        self.symtab.exit_scope()
        return node.name

    # ------------------------------------------------------------------
    # Statements
    # ------------------------------------------------------------------
    def visit_AssignStmt(self, node: AssignStmt):
        # The target must exist before it can be assigned to.
        sym = self.symtab.retrieve_symbol(node.target)
        if not sym:
            self.error(f"Assignment to undeclared variable '{node.target}'.")
            return
        # The assigned value's type must be compatible with the variable's type.
        val_type = self.visit(node.value)
        if not self._is_compatible(sym.symbol_type, val_type):
            self.error(f"Type mismatch in assignment to '{node.target}': expected '{sym.symbol_type}', got '{val_type}'.")

    def visit_IfStmt(self, node: IfStmt):
        # Zara has no separate boolean type: comparisons produce int (1/0).
        cond_type = self.visit(node.condition)
        if cond_type not in ("int", "bool"):
            self.error(f"If condition must evaluate to boolean/int, got '{cond_type}'.")

        # Each branch gets its own scope so variables declared inside don't leak out.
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
        # Body is checked inside its own scope.
        self.symtab.enter_scope("do_while")
        for stmt in node.body:
            self.visit(stmt)
        self.symtab.exit_scope()

        # The condition is evaluated after the body, so it is checked outside
        # the body's scope (body-local variables are not visible in it).
        cond_type = self.visit(node.condition)
        if cond_type not in ("int", "bool"):
            self.error(f"Do-while condition must evaluate to boolean/int, got '{cond_type}'.")

    def visit_ForStmt(self, node: ForStmt):
        # One scope covers init, condition, update and body, so a loop
        # variable declared in init is visible throughout the loop only.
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
        # 'return' is only legal inside a function or method.
        if self.current_function_return_type is None:
            self.error("'return' statement outside of function.")
            return
        # A bare 'return' counts as returning "void".
        ret_val_type = self.visit(node.value) if node.value else "void"
        if not self._is_compatible(self.current_function_return_type, ret_val_type):
            self.error(
                f"Return type mismatch: function expects '{self.current_function_return_type}', got '{ret_val_type}'."
            )

    def visit_ExprStmt(self, node: ExprStmt):
        # An expression used as a statement (e.g. a function call): just check it.
        self.visit(node.expr)

    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------
    def visit_BinaryOp(self, node: BinaryOp) -> str:
        left_type = self.visit(node.left)
        right_type = self.visit(node.right)

        # If an operand already had an error, don't report another one on top of it.
        if left_type == "error" or right_type == "error":
            return "error"

        # Arithmetic: both operands numeric. Result is float if either side is float.
        if node.op in ("*", "/", "-"):
            if left_type in ("int", "float") and right_type in ("int", "float"):
                return "float" if "float" in (left_type, right_type) else "int"
            self.error(f"Operator '{node.op}' requires numeric operands, got '{left_type}' and '{right_type}'.")
            return "error"

        # Greater-than: numeric operands, result is int (1 or 0).
        if node.op == ">":
            if left_type in ("int", "float") and right_type in ("int", "float"):
                return "int"  # Zara represents booleans as int (1/0)
            self.error(f"Operator '>' requires numeric operands, got '{left_type}' and '{right_type}'.")
            return "error"

        # Equality: types must be compatible in either direction (so int == float is allowed).
        if node.op == "==":
            if self._is_compatible(left_type, right_type) or self._is_compatible(right_type, left_type):
                return "int"
            self.error(f"Cannot compare incompatible types '{left_type}' and '{right_type}' with '=='.")
            return "error"

        # Unknown operator (should not happen if the parser is correct).
        return "error"

    def visit_Literal(self, node: Literal) -> str:
        # The lexer/parser already tagged the literal's type (int, float, string).
        return node.literal_type

    def visit_Identifier(self, node: Identifier) -> str:
        # Look the name up through the scope chain (innermost scope first).
        sym = self.symtab.retrieve_symbol(node.name)
        if not sym:
            self.error(f"Undeclared identifier '{node.name}'.")
            return "error"
        return sym.symbol_type

    def visit_MemberAccess(self, node: MemberAccess) -> str:
        # Handles obj.member (field access, or the callee part of a method call).
        obj_type = self.visit(node.obj)
        if obj_type == "error":
            return "error"

        # Built-in Stack & Array helper methods (e.g., s.push(x), s.pop(), arr.get(i), arr.set(i, v)).
        # The real argument checking happens in visit_CallExpr.
        if obj_type in ("stack", "array"):
            return f"{obj_type}.{node.member}"

        # Otherwise the object must be an instance of a declared class.
        if obj_type not in self.class_tables:
            self.error(f"Cannot access member '{node.member}' on non-object type '{obj_type}'.")
            return "error"

        # The member must exist in the class (including inherited members).
        members = self.class_tables[obj_type]["members"]
        if node.member not in members:
            self.error(f"Class '{obj_type}' has no member '{node.member}'.")
            return "error"

        # Fields return their type; methods return a marker string.
        info = members[node.member]
        return info[1] if info[0] == "field" else f"method:{obj_type}.{node.member}"

    def visit_CallExpr(self, node: CallExpr) -> str:
        # Case 1: Constructor call. A call whose name is a class creates an object
        # of that class, so the result type is the class name.
        if isinstance(node.callee, Identifier) and node.callee.name in self.class_tables:
            return node.callee.name

        # Case 2: Stack & Array built-in operations, with element-type checking.
        if isinstance(node.callee, MemberAccess) and isinstance(node.callee.obj, Identifier):
            sym = self.symtab.retrieve_symbol(node.callee.obj.name)

            # --- Stack: push(value) / pop() ---
            if sym and sym.symbol_type == "stack":
                if node.callee.member == "push":
                    if len(node.args) != 1:
                        self.error(f"Stack '{sym.name}.push()' expects 1 argument, got {len(node.args)}.")
                        return "error"
                    arg_t = self.visit(node.args[0])
                    # The pushed value must match the stack's declared element type.
                    if not self._is_compatible(sym.element_type, arg_t):
                        self.error(
                            f"Stack '{sym.name}' holds '{sym.element_type}', cannot push '{arg_t}'."
                        )
                    return "void"
                elif node.callee.member == "pop":
                    if len(node.args) != 0:
                        self.error(f"Stack '{sym.name}.pop()' takes 0 arguments.")
                    # pop() yields a value of the stack's element type.
                    return sym.element_type
                else:
                    self.error(f"Unknown stack method '{node.callee.member}'.")
                    return "error"

            # --- Array: set(index, value) / get(index) ---
            if sym and sym.symbol_type == "array":
                if node.callee.member == "set":
                    if len(node.args) != 2:
                        self.error(f"Array '{sym.name}.set(index, value)' expects 2 arguments.")
                        return "error"
                    idx_t = self.visit(node.args[0])
                    val_t = self.visit(node.args[1])
                    # Index must be an int; the value must match the element type.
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

        # Case 3: Method call on an object: obj.method(args).
        if isinstance(node.callee, MemberAccess):
            obj_type = self.visit(node.callee.obj)
            if obj_type in self.class_tables:
                member = self.class_tables[obj_type]["members"].get(node.callee.member)
                # The member must exist and must be a method (not a field).
                if not member or member[0] != "method":
                    self.error(f"'{node.callee.member}' is not a valid method on '{obj_type}'.")
                    return "error"
                _, ret_type, params = member
                # Validate argument count and types against the method signature.
                self._check_call_args(node.callee.member, params, node.args)
                return ret_type

        # Case 4: Standard function call: foo(args).
        if isinstance(node.callee, Identifier):
            sym = self.symtab.retrieve_symbol(node.callee.name)
            # The name must exist and refer to a function, not a variable.
            if not sym or sym.kind != "function":
                self.error(f"Call to undeclared function '{node.callee.name}'.")
                return "error"
            # sym.params is [(p_name, p_type)], convert to [(p_type, p_name)]
            # because _check_call_args expects (type, name) pairs.
            expected = [(p_type, p_name) for p_name, p_type in sym.params]
            self._check_call_args(node.callee.name, expected, node.args)
            return sym.return_type

        # None of the cases matched, so the thing being called is not callable.
        self.error("Invalid call target.")
        return "error"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _check_call_args(self, func_name: str, expected_params: list, args: List[ASTNode]):
        """
        Check a call against a signature.
        expected_params: [(param_type, param_name), ...]
        args:            the argument expression nodes at the call site.
        """
        # First the argument count...
        if len(args) != len(expected_params):
            self.error(f"Function '{func_name}' expects {len(expected_params)} args, got {len(args)}.")
            return
        # ...then each argument's type against the matching parameter.
        for idx, ((exp_type, p_name), arg_node) in enumerate(zip(expected_params, args)):
            arg_type = self.visit(arg_node)
            if not self._is_compatible(exp_type, arg_type):
                self.error(
                    f"Argument {idx + 1} ('{p_name}') of '{func_name}' expects '{exp_type}', got '{arg_type}'."
                )

    def _is_compatible(self, target_type: str, source_type: str) -> bool:
        """
        Can a value of source_type be stored in / passed as target_type?
        Rules: identical types are fine, and int may widen to float.
        (float -> int is NOT allowed because it would lose information.)
        """
        if target_type == source_type:
            return True
        if target_type == "float" and source_type == "int":
            return True  # Implicit widening int -> float
        return False


# --- Demonstration with Valid and Invalid Semantic Programs ---
if __name__ == "__main__":
    # A program that should pass every semantic check.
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

    # A program with one deliberate semantic error per line (see the comments).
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

    # Pipeline: source -> tokens -> AST -> semantic analysis.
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
