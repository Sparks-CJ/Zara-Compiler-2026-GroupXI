from dataclasses import dataclass
from typing import List, Optional, Tuple
from lexer import ZaraLexer
from parser_rd import (
    ASTNode, Program, VarDecl, FuncDecl, ClassDecl,
    AssignStmt, IfStmt, DoWhileStmt, ForStmt, ReturnStmt,
    ExprStmt, BinaryOp, Literal, Identifier, CallExpr, MemberAccess,
    RecursiveDescentParser
)


@dataclass
class TACInstruction:
    op: str
    arg1: Optional[str] = None
    arg2: Optional[str] = None
    result: Optional[str] = None

    def __str__(self) -> str:
        if self.op == "LABEL":
            return f"{self.result}:"
        if self.op == "FUNC_BEGIN":
            return f"\nfunc_begin {self.result}:"
        if self.op == "FUNC_END":
            return f"func_end {self.result}"
        if self.op == "GOTO":
            return f"    goto {self.result}"
        if self.op == "IF_FALSE":
            return f"    if_false {self.arg1} goto {self.result}"
        if self.op == "IF_TRUE":
            return f"    if_true {self.arg1} goto {self.result}"
        if self.op == "ASSIGN":
            return f"    {self.result} = {self.arg1}"
        if self.op == "PARAM":
            return f"    param {self.arg1}"
        if self.op == "CALL":
            return f"    {self.result} = call {self.arg1}, {self.arg2}"
        if self.op == "RETURN":
            return f"    return {self.arg1}" if self.arg1 is not None else "    return"
        if self.op == "ALLOC_ARR":
            return f"    {self.result} = alloc_array {self.arg1}, {self.arg2}"
        if self.op == "ALLOC_STACK":
            return f"    {self.result} = alloc_stack {self.arg1}"
        if self.op == "NEW_OBJ":
            return f"    {self.result} = new {self.arg1}"
        if self.op == "GET_FIELD":
            return f"    {self.result} = {self.arg1}.{self.arg2}"
        return f"    {self.result} = {self.arg1} {self.op} {self.arg2}"


@dataclass
class SynthesizedAttr:
    place: Optional[str]
    code: List[TACInstruction]


class TACGenerator:
    def __init__(self):
        self.temp_counter = 0
        self.label_counter = 0

    def new_temp(self) -> str:
        name = f"t{self.temp_counter}"
        self.temp_counter += 1
        return name

    def new_label(self) -> str:
        name = f"L{self.label_counter}"
        self.label_counter += 1
        return name

    def generate(self, program: Program) -> List[TACInstruction]:
        instructions: List[TACInstruction] = []
        for stmt in program.statements:
            attr = self.sdt_translate(stmt)
            instructions.extend(attr.code)
        return instructions

    def sdt_translate(self, node: ASTNode) -> SynthesizedAttr:
        method = f"sdt_{type(node).__name__}"
        translator = getattr(self, method, None)
        if translator is None:
            raise NotImplementedError(f"No SDT rule defined for {type(node).__name__}")
        return translator(node)

    # --- Declarations ---
    def sdt_VarDecl(self, node: VarDecl) -> SynthesizedAttr:
        if node.var_type == "array":
            return SynthesizedAttr(
                place=node.name,
                code=[TACInstruction("ALLOC_ARR", node.element_type, str(node.size), node.name)]
            )
        if node.var_type == "stack":
            return SynthesizedAttr(
                place=node.name,
                code=[TACInstruction("ALLOC_STACK", node.element_type, None, node.name)]
            )
        if node.initializer is not None:
            init_attr = self.sdt_translate(node.initializer)
            code = list(init_attr.code)
            code.append(TACInstruction("ASSIGN", init_attr.place, None, node.name))
            return SynthesizedAttr(place=node.name, code=code)
        return SynthesizedAttr(place=node.name, code=[])

    def sdt_FuncDecl(self, node: FuncDecl, class_prefix: str = "") -> SynthesizedAttr:
        func_label = f"{class_prefix}_{node.name}" if class_prefix else node.name
        code = [TACInstruction("FUNC_BEGIN", result=func_label)]
        for stmt in node.body:
            code.extend(self.sdt_translate(stmt).code)
        code.append(TACInstruction("FUNC_END", result=func_label))
        return SynthesizedAttr(place=func_label, code=code)

    def sdt_ClassDecl(self, node: ClassDecl) -> SynthesizedAttr:
        code: List[TACInstruction] = []
        for member in node.members:
            if isinstance(member, FuncDecl):
                code.extend(self.sdt_FuncDecl(member, class_prefix=node.name).code)
        return SynthesizedAttr(place=node.name, code=code)

    # --- Statements ---
    def sdt_AssignStmt(self, node: AssignStmt) -> SynthesizedAttr:
        val_attr = self.sdt_translate(node.value)
        code = list(val_attr.code)
        code.append(TACInstruction("ASSIGN", val_attr.place, None, node.target))
        return SynthesizedAttr(place=node.target, code=code)

    def sdt_IfStmt(self, node: IfStmt) -> SynthesizedAttr:
        cond_attr = self.sdt_translate(node.condition)
        else_label = self.new_label()
        end_label = self.new_label()

        code = list(cond_attr.code)
        if node.else_branch:
            code.append(TACInstruction("IF_FALSE", cond_attr.place, None, else_label))
            for stmt in node.then_branch:
                code.extend(self.sdt_translate(stmt).code)
            code.append(TACInstruction("GOTO", result=end_label))
            code.append(TACInstruction("LABEL", result=else_label))
            for stmt in node.else_branch:
                code.extend(self.sdt_translate(stmt).code)
            code.append(TACInstruction("LABEL", result=end_label))
        else:
            code.append(TACInstruction("IF_FALSE", cond_attr.place, None, end_label))
            for stmt in node.then_branch:
                code.extend(self.sdt_translate(stmt).code)
            code.append(TACInstruction("LABEL", result=end_label))

        return SynthesizedAttr(place=None, code=code)

    def sdt_DoWhileStmt(self, node: DoWhileStmt) -> SynthesizedAttr:
        start_label = self.new_label()
        code = [TACInstruction("LABEL", result=start_label)]
        for stmt in node.body:
            code.extend(self.sdt_translate(stmt).code)
        cond_attr = self.sdt_translate(node.condition)
        code.extend(cond_attr.code)
        code.append(TACInstruction("IF_TRUE", cond_attr.place, None, start_label))
        return SynthesizedAttr(place=None, code=code)

    def sdt_ForStmt(self, node: ForStmt) -> SynthesizedAttr:
        cond_label = self.new_label()
        end_label = self.new_label()

        code = list(self.sdt_translate(node.init).code)
        code.append(TACInstruction("LABEL", result=cond_label))
        cond_attr = self.sdt_translate(node.condition)
        code.extend(cond_attr.code)
        code.append(TACInstruction("IF_FALSE", cond_attr.place, None, end_label))

        for stmt in node.body:
            code.extend(self.sdt_translate(stmt).code)
        code.extend(self.sdt_translate(node.update).code)
        code.append(TACInstruction("GOTO", result=cond_label))
        code.append(TACInstruction("LABEL", result=end_label))
        return SynthesizedAttr(place=None, code=code)

    def sdt_ReturnStmt(self, node: ReturnStmt) -> SynthesizedAttr:
        if node.value is None:
            return SynthesizedAttr(place=None, code=[TACInstruction("RETURN")])
        val_attr = self.sdt_translate(node.value)
        code = list(val_attr.code)
        code.append(TACInstruction("RETURN", val_attr.place))
        return SynthesizedAttr(place=val_attr.place, code=code)

    def sdt_ExprStmt(self, node: ExprStmt) -> SynthesizedAttr:
        return self.sdt_translate(node.expr)

    # --- Expressions (Synthesized .place and .code) ---
    def sdt_BinaryOp(self, node: BinaryOp) -> SynthesizedAttr:
        left_attr = self.sdt_translate(node.left)
        right_attr = self.sdt_translate(node.right)
        place = self.new_temp()
        code = list(left_attr.code) + list(right_attr.code)
        code.append(TACInstruction(node.op, left_attr.place, right_attr.place, place))
        return SynthesizedAttr(place=place, code=code)

    def sdt_Literal(self, node: Literal) -> SynthesizedAttr:
        val_str = f'"{node.value}"' if node.literal_type == "string" else str(node.value)
        return SynthesizedAttr(place=val_str, code=[])

    def sdt_Identifier(self, node: Identifier) -> SynthesizedAttr:
        return SynthesizedAttr(place=node.name, code=[])

    def sdt_MemberAccess(self, node: MemberAccess) -> SynthesizedAttr:
        obj_attr = self.sdt_translate(node.obj)
        place = self.new_temp()
        code = list(obj_attr.code)
        code.append(TACInstruction("GET_FIELD", obj_attr.place, node.member, place))
        return SynthesizedAttr(place=place, code=code)

    def sdt_CallExpr(self, node: CallExpr) -> SynthesizedAttr:
        code: List[TACInstruction] = []

        # Method call: obj.method(args...) -> passes 'obj' as implicit first parameter ('this')
        if isinstance(node.callee, MemberAccess):
            obj_attr = self.sdt_translate(node.callee.obj)
            code.extend(obj_attr.code)
            code.append(TACInstruction("PARAM", obj_attr.place))
            for arg in node.args:
                arg_attr = self.sdt_translate(arg)
                code.extend(arg_attr.code)
                code.append(TACInstruction("PARAM", arg_attr.place))
            ret_temp = self.new_temp()
            code.append(TACInstruction("CALL", f"method:{node.callee.member}", str(len(node.args) + 1), ret_temp))
            return SynthesizedAttr(place=ret_temp, code=code)

        # Standard function or constructor call
        if isinstance(node.callee, Identifier):
            for arg in node.args:
                arg_attr = self.sdt_translate(arg)
                code.extend(arg_attr.code)
                code.append(TACInstruction("PARAM", arg_attr.place))
            ret_temp = self.new_temp()
            code.append(TACInstruction("CALL", node.callee.name, str(len(node.args)), ret_temp))
            return SynthesizedAttr(place=ret_temp, code=code)

        raise ValueError("Unsupported call expression in TAC generator.")


# --- Demonstration: SDT & TAC Generation ---
if __name__ == "__main__":
    sample_zara = """
    class Sensor {
        func int calibrate(int raw, int offset) {
            int factor = 4 * 2;
            int adjusted = raw * factor - offset;
            if (adjusted > 100) {
                adjusted = 100;
            } else {
                adjusted = adjusted / 2;
            }
            for (int i = 3; i > 0; i = i - 1) {
                adjusted = adjusted - 1;
            }
            return adjusted;
        }
    }

    Sensor s = new Sensor();
    int reading = s.calibrate(30, 10);
    """

    lexer = ZaraLexer()
    tokens, _ = lexer.tokenize(sample_zara)
    ast = RecursiveDescentParser(tokens).parse()

    tac_gen = TACGenerator()
    tac_code = tac_gen.generate(ast)

    print("=== GENERATED THREE-ADDRESS CODE (TAC) ===")
    for instr in tac_code:
        print(instr)
