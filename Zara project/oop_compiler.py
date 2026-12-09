from dataclasses import dataclass, field
from typing import Dict, List, Optional
from lexer import ZaraLexer
from parser_rd import (
    ASTNode, Program, VarDecl, FuncDecl, ClassDecl,
    AssignStmt, IfStmt, DoWhileStmt, ForStmt, ReturnStmt,
    ExprStmt, BinaryOp, Literal, Identifier, CallExpr, MemberAccess,
    RecursiveDescentParser
)
from ir_tac import TACInstruction, SynthesizedAttr, TACGenerator


@dataclass
class ClassLayout:
    name: str
    parent: Optional[str]
    fields: List[str] = field(default_factory=list)          # Ordered field names (slot 0 = vtable)
    field_types: Dict[str, str] = field(default_factory=dict)
    vtable: Dict[str, str] = field(default_factory=dict)       # method_name -> resolved label (e.g., Dog_speak)

    def object_size_bytes(self) -> int:
        # 8 bytes for vtable pointer + 8 bytes per field
        return 8 + (len(self.fields) * 8)

    def field_offset(self, field_name: str) -> int:
        # Slot 0 (offset 0) is reserved for vtable pointer
        return (self.fields.index(field_name) + 1) * 8

    def vtable_slot(self, method_name: str) -> int:
        return list(self.vtable.keys()).index(method_name)


class OOPCompiler(TACGenerator):
    def __init__(self):
        super().__init__()
        self.class_layouts: Dict[str, ClassLayout] = {}
        self.var_types: Dict[str, str] = {}
        self.current_class: Optional[ClassLayout] = None

    def compile_program(self, program: Program) -> List[TACInstruction]:
        # Pass 1: Build class hierarchies, field offsets, and vtables
        for stmt in program.statements:
            if isinstance(stmt, ClassDecl):
                self._register_class(stmt)

        # Pass 2: Emit vtable metadata and lower AST to OOP-aware TAC
        instructions: List[TACInstruction] = []
        for cls_name, layout in self.class_layouts.items():
            vtable_entries = ", ".join(f"{m}->{lbl}" for m, lbl in layout.vtable.items())
            instructions.append(TACInstruction("VTABLE", cls_name, vtable_entries, f"vtable_{cls_name}"))

        for stmt in program.statements:
            instructions.extend(self.sdt_translate(stmt).code)

        return instructions

    def _register_class(self, node: ClassDecl):
        parent_layout = self.class_layouts.get(node.parent) if node.parent else None
        fields = list(parent_layout.fields) if parent_layout else []
        field_types = dict(parent_layout.field_types) if parent_layout else {}
        vtable = dict(parent_layout.vtable) if parent_layout else {}

        for member in node.members:
            if isinstance(member, VarDecl):
                if member.name not in fields:
                    fields.append(member.name)
                field_types[member.name] = member.var_type
            elif isinstance(member, FuncDecl):
                # Overrides parent entry in vtable if already present, otherwise appends
                vtable[member.name] = f"{node.name}_{member.name}"

        self.class_layouts[node.name] = ClassLayout(
            name=node.name,
            parent=node.parent,
            fields=fields,
            field_types=field_types,
            vtable=vtable
        )

    # --- Overridden SDT Rules for OOP Support ---
    def sdt_VarDecl(self, node: VarDecl) -> SynthesizedAttr:
        self.var_types[node.name] = node.var_type
        return super().sdt_VarDecl(node)

    def sdt_ClassDecl(self, node: ClassDecl) -> SynthesizedAttr:
        layout = self.class_layouts[node.name]
        self.current_class = layout
        code: List[TACInstruction] = []

        for member in node.members:
            if isinstance(member, FuncDecl):
                func_label = f"{node.name}_{member.name}"
                code.append(TACInstruction("FUNC_BEGIN", "this", None, func_label))
                # Register parameter types inside method scope
                for p_type, p_name in member.params:
                    self.var_types[p_name] = p_type
                for stmt in member.body:
                    code.extend(self.sdt_translate(stmt).code)
                code.append(TACInstruction("FUNC_END", result=func_label))

        self.current_class = None
        return SynthesizedAttr(place=node.name, code=code)

    def sdt_Identifier(self, node: Identifier) -> SynthesizedAttr:
        # Resolve implicit 'this.field' inside class methods
        if self.current_class and node.name in self.current_class.fields and node.name not in self.var_types:
            offset = self.current_class.field_offset(node.name)
            temp = self.new_temp()
            return SynthesizedAttr(
                place=temp,
                code=[TACInstruction("LOAD_FIELD", "this", f"offset_{offset}({node.name})", temp)]
            )
        return SynthesizedAttr(place=node.name, code=[])

    def sdt_AssignStmt(self, node: AssignStmt) -> SynthesizedAttr:
        # Resolve assignment to implicit 'this.field' inside class methods
        if self.current_class and node.target in self.current_class.fields and node.target not in self.var_types:
            val_attr = self.sdt_translate(node.value)
            offset = self.current_class.field_offset(node.target)
            code = list(val_attr.code)
            code.append(TACInstruction("STORE_FIELD", "this", f"offset_{offset}({node.target})", val_attr.place))
            return SynthesizedAttr(place=node.target, code=code)
        return super().sdt_AssignStmt(node)

    def sdt_MemberAccess(self, node: MemberAccess) -> SynthesizedAttr:
        obj_attr = self.sdt_translate(node.obj)
        obj_type = self.var_types.get(obj_attr.place)
        temp = self.new_temp()
        code = list(obj_attr.code)

        if obj_type in self.class_layouts:
            layout = self.class_layouts[obj_type]
            offset = layout.field_offset(node.member)
            code.append(TACInstruction("LOAD_FIELD", obj_attr.place, f"offset_{offset}({node.member})", temp))
        else:
            code.append(TACInstruction("GET_FIELD", obj_attr.place, node.member, temp))
        return SynthesizedAttr(place=temp, code=code)

    def sdt_CallExpr(self, node: CallExpr) -> SynthesizedAttr:
        code: List[TACInstruction] = []

        # 1. Object instantiation: new ClassName()
        if isinstance(node.callee, Identifier) and node.callee.name in self.class_layouts:
            cls_name = node.callee.name
            layout = self.class_layouts[cls_name]
            obj_temp = self.new_temp()
            code.append(TACInstruction("ALLOC_OBJ", cls_name, f"size_{layout.object_size_bytes()}", obj_temp))
            code.append(TACInstruction("SET_VTABLE", obj_temp, f"vtable_{cls_name}", obj_temp))

            # Initialize default field values if declared
            return SynthesizedAttr(place=obj_temp, code=code)

        # 2. Virtual method call on object: obj.method(args)
        if isinstance(node.callee, MemberAccess):
            obj_attr = self.sdt_translate(node.callee.obj)
            code.extend(obj_attr.code)
            obj_type = self.var_types.get(obj_attr.place)

            # Push 'this' pointer followed by explicit arguments
            code.append(TACInstruction("PARAM", obj_attr.place))
            for arg in node.args:
                arg_attr = self.sdt_translate(arg)
                code.extend(arg_attr.code)
                code.append(TACInstruction("PARAM", arg_attr.place))

            ret_temp = self.new_temp()
            if obj_type in self.class_layouts:
                layout = self.class_layouts[obj_type]
                slot = layout.vtable_slot(node.callee.member)
                resolved_fn = layout.vtable[node.callee.member]
                code.append(
                    TACInstruction(
                        "VCALL",
                        f"{obj_attr.place}.vtable[{slot}] ({resolved_fn})",
                        str(len(node.args) + 1),
                        ret_temp
                    )
                )
            else:
                code.append(TACInstruction("CALL", f"method:{node.callee.member}", str(len(node.args) + 1), ret_temp))
            return SynthesizedAttr(place=ret_temp, code=code)

        return super().sdt_CallExpr(node)


def format_oop_tac(instr: TACInstruction) -> str:
    if instr.op == "VTABLE":
        return f".vtable {instr.result}: [{instr.arg2}]"
    if instr.op == "ALLOC_OBJ":
        return f"    {instr.result} = alloc_object {instr.arg1} ({instr.arg2})"
    if instr.op == "SET_VTABLE":
        return f"    *{instr.result} = &{instr.arg2}"
    if instr.op == "LOAD_FIELD":
        return f"    {instr.result} = *({instr.arg1} + {instr.arg2})"
    if instr.op == "STORE_FIELD":
        return f"    *({instr.arg1} + {instr.arg2}) = {instr.result}"
    if instr.op == "VCALL":
        return f"    {instr.result} = vcall {instr.arg1}, argc={instr.arg2}"
    return str(instr)


# --- Demonstration: Class Hierarchy, Inheritance, Method Overriding & Object Calls ---
if __name__ == "__main__":
    oop_zara = """
    class Animal {
        int age;
        func int speak() {
            return 1;
        }
        func int get_age() {
            return age;
        }
    }

    class Dog inherits Animal {
        int breed_code;
        func int speak() {
            return 2;
        }
        func int init_dog(int a, int b) {
            age = a;
            breed_code = b;
            return age;
        }
    }

    Dog rex = new Dog();
    int a = rex.init_dog(4, 101);
    int sound = rex.speak();
    int years = rex.get_age();
    """

    lexer = ZaraLexer()
    tokens, _ = lexer.tokenize(oop_zara)
    ast = RecursiveDescentParser(tokens).parse()

    oop_gen = OOPCompiler()
    tac_instructions = oop_gen.compile_program(ast)

    print("=== CLASS LAYOUTS & VTABLES ===")
    for name, layout in oop_gen.class_layouts.items():
        print(f"Class '{name}' (parent={layout.parent}, size={layout.object_size_bytes()}B):")
        print(f"  Fields: {layout.fields}")
        print(f"  VTable: {layout.vtable}")

    print("\n=== GENERATED OOP THREE-ADDRESS CODE ===")
    for instr in tac_instructions:
        print(format_oop_tac(instr))