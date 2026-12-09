import re
from typing import Dict, List
from ir_tac import TACInstruction
from lexer import ZaraLexer
from parser_rd import RecursiveDescentParser
from oop_compiler import OOPCompiler


class X86CodeGenerator:
    ARG_REGISTERS = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"]

    def __init__(self):
        self.asm: List[str] = []
        self.data_section: List[str] = []
        self.stack_offsets: Dict[str, int] = {}
        self.current_stack_size = 0
        self.pending_params: List[str] = []
        self.string_counter = 0

    def _get_slot(self, var: str) -> str:
        # Numeric immediate
        if re.fullmatch(r"-?\d+", var):
            return var
        # Float immediate (truncated/bit-cast simplified for integer register demo)
        if re.fullmatch(r"-?\d+\.\d+", var):
            return str(int(float(var)))
        # String literal -> allocate in .data
        if var.startswith('"') and var.endswith('"'):
            lbl = f"str_{self.string_counter}"
            self.string_counter += 1
            self.data_section.append(f"    {lbl} db {var}, 0")
            return lbl
        # Local variable or temporary on stack
        if var not in self.stack_offsets:
            self.current_stack_size += 8
            self.stack_offsets[var] = self.current_stack_size
        return f"QWORD PTR [rbp - {self.stack_offsets[var]}]"

    def _load_to_reg(self, operand: str, reg: str):
        slot = self._get_slot(operand)
        if slot.startswith("str_"):
            self.asm.append(f"    lea {reg}, [{slot}]")
        else:
            self.asm.append(f"    mov {reg}, {slot}")

    def _store_from_reg(self, reg: str, dest: str):
        slot = self._get_slot(dest)
        self.asm.append(f"    mov {slot}, {reg}")

    def generate(self, instructions: List[TACInstruction]) -> str:
        self.asm.clear()
        self.data_section.clear()

        # Pass 1: Extract VTABLE directives into .data section
        exec_instructions: List[TACInstruction] = []
        for instr in instructions:
            if instr.op == "VTABLE":
                # arg2 format: "speak->Dog_speak, get_age->Animal_get_age"
                targets = [pair.split("->")[1] for pair in instr.arg2.split(", ") if "->" in pair]
                entries = ", ".join(targets) if targets else "0"
                self.data_section.append(f"    {instr.result} dq {entries}")
            else:
                exec_instructions.append(instr)

        # Separate top-level main instructions from function/method definitions
        func_blocks: List[List[TACInstruction]] = []
        main_instrs: List[TACInstruction] = []
        curr_func: List[TACInstruction] = []
        in_func = False

        for instr in exec_instructions:
            if instr.op == "FUNC_BEGIN":
                in_func = True
                curr_func = [instr]
            elif instr.op == "FUNC_END":
                curr_func.append(instr)
                func_blocks.append(curr_func)
                in_func = False
            elif in_func:
                curr_func.append(instr)
            else:
                main_instrs.append(instr)

        self.asm.append("section .text")
        self.asm.append("    global main")
        self.asm.append("    extern malloc")

        # Emit all compiled functions and methods
        for block in func_blocks:
            self._emit_function(block)

        # Emit entry point 'main' for top-level statements
        if main_instrs:
            wrapped_main = (
                [TACInstruction("FUNC_BEGIN", result="main")]
                + main_instrs
                + [TACInstruction("RETURN", "0"), TACInstruction("FUNC_END", result="main")]
            )
            self._emit_function(wrapped_main)

        output = []
        if self.data_section:
            output.append("section .data")
            output.extend(self.data_section)
            output.append("")
        output.extend(self.asm)
        return "\n".join(output)

    def _emit_function(self, block: List[TACInstruction]):
        header = block[0]
        func_name = header.result
        self.stack_offsets.clear()
        self.current_stack_size = 0
        self.pending_params.clear()

        # Pre-scan variables to compute aligned stack frame size
        for instr in block[1:-1]:
            for operand in (instr.arg1, instr.arg2, instr.result):
                if operand and not operand.startswith(("L", "vtable_", "size_", "offset_", '"')) and not re.fullmatch(r"-?\d+(\.\d+)?", operand):
                    if "(" not in operand and "." not in operand and ":" not in operand:
                        self._get_slot(operand)

        # 16-byte stack alignment
        frame_size = ((self.current_stack_size + 15) // 16) * 16

        self.asm.append(f"\n{func_name}:")
        self.asm.append("    push rbp")
        self.asm.append("    mov rbp, rsp")
        if frame_size > 0:
            self.asm.append(f"    sub rsp, {frame_size}")

        # If method has implicit 'this' pointer in rdi, save it to local slot 'this'
        if header.arg1 == "this":
            self._store_from_reg("rdi", "this")

        for instr in block[1:-1]:
            self._emit_instruction(instr)

        self.asm.append(f".L_exit_{func_name}:")
        self.asm.append("    mov rsp, rbp")
        self.asm.append("    pop rbp")
        self.asm.append("    ret")

    def _emit_instruction(self, instr: TACInstruction):
        op = instr.op

        if op == "LABEL":
            self.asm.append(f"{instr.result}:")

        elif op == "GOTO":
            self.asm.append(f"    jmp {instr.result}")

        elif op == "IF_FALSE":
            self._load_to_reg(instr.arg1, "rax")
            self.asm.append("    cmp rax, 0")
            self.asm.append(f"    je {instr.result}")

        elif op == "IF_TRUE":
            self._load_to_reg(instr.arg1, "rax")
            self.asm.append("    cmp rax, 0")
            self.asm.append(f"    jne {instr.result}")

        elif op == "ASSIGN":
            self._load_to_reg(instr.arg1, "rax")
            self._store_from_reg("rax", instr.result)

        elif op == "-":
            self._load_to_reg(instr.arg1, "rax")
            self._load_to_reg(instr.arg2, "rbx")
            self.asm.append("    sub rax, rbx")
            self._store_from_reg("rax", instr.result)

        elif op == "*":
            self._load_to_reg(instr.arg1, "rax")
            self._load_to_reg(instr.arg2, "rbx")
            self.asm.append("    imul rax, rbx")
            self._store_from_reg("rax", instr.result)

        elif op == "/":
            self._load_to_reg(instr.arg1, "rax")
            self.asm.append("    cqo")  # Sign-extend RAX into RDX:RAX
            self._load_to_reg(instr.arg2, "rbx")
            self.asm.append("    idiv rbx")
            self._store_from_reg("rax", instr.result)

        elif op in (">", "=="):
            self._load_to_reg(instr.arg1, "rax")
            self._load_to_reg(instr.arg2, "rbx")
            self.asm.append("    cmp rax, rbx")
            set_instr = "setg al" if op == ">" else "sete al"
            self.asm.append(f"    {set_instr}")
            self.asm.append("    movzx rax, al")
            self._store_from_reg("rax", instr.result)

        elif op == "ALLOC_OBJ":
            # arg2 format: "size_24"
            byte_size = instr.arg2.split("_")[1]
            self.asm.append(f"    mov rdi, {byte_size}")
            self.asm.append("    call malloc")
            self._store_from_reg("rax", instr.result)

        elif op == "SET_VTABLE":
            self._load_to_reg(instr.arg1, "rax")
            self.asm.append(f"    lea rbx, [{instr.arg2}]")
            self.asm.append("    mov QWORD PTR [rax], rbx")

        elif op == "LOAD_FIELD":
            # arg2 format: "offset_8(age)"
            offset = int(instr.arg2.split("_")[1].split("(")[0])
            self._load_to_reg(instr.arg1, "rax")
            self.asm.append(f"    mov rbx, QWORD PTR [rax + {offset}]")
            self._store_from_reg("rbx", instr.result)

        elif op == "STORE_FIELD":
            offset = int(instr.arg2.split("_")[1].split("(")[0])
            self._load_to_reg(instr.arg1, "rax")
            self._load_to_reg(instr.result, "rbx")
            self.asm.append(f"    mov QWORD PTR [rax + {offset}], rbx")

        elif op == "PARAM":
            self.pending_params.append(instr.arg1)

        elif op == "CALL":
            for idx, param in enumerate(self.pending_params):
                if idx < len(self.ARG_REGISTERS):
                    self._load_to_reg(param, self.ARG_REGISTERS[idx])
                else:
                    self._load_to_reg(param, "rax")
                    self.asm.append("    push rax")
            self.pending_params.clear()
            self.asm.append(f"    call {instr.arg1}")
            if instr.result:
                self._store_from_reg("rax", instr.result)

        elif op == "VCALL":
            # arg1 format: "rex.vtable[0] (Dog_speak)"
            obj_name = instr.arg1.split(".")[0]
            slot_idx = int(instr.arg1.split("[")[1].split("]")[0])
            for idx, param in enumerate(self.pending_params):
                if idx < len(self.ARG_REGISTERS):
                    self._load_to_reg(param, self.ARG_REGISTERS[idx])
            self.pending_params.clear()
            self._load_to_reg(obj_name, "rax")
            self.asm.append("    mov rax, QWORD PTR [rax]          ; load vtable pointer")
            self.asm.append(f"    call QWORD PTR [rax + {slot_idx * 8}]     ; indirect vtable call")
            if instr.result:
                self._store_from_reg("rax", instr.result)

        elif op == "RETURN":
            if instr.arg1 is not None:
                self._load_to_reg(instr.arg1, "rax")
            self.asm.append("    ret")


# --- Demonstration: Full End-to-End Compilation to x86-64 Assembly ---
if __name__ == "__main__":
    zara_source = """
    class Animal {
        func int speak() {
            return 1;
        }
    }

    class Dog inherits Animal {
        func int speak() {
            return 2;
        }
    }

    func int compute(int x, int y) {
        int res = x * 3 - y;
        if (res > 10) {
            res = res / 2;
        }
        return res;
    }

    Dog d = new Dog();
    int s = d.speak();
    int v = compute(8, 4);
    """

    tokens, _ = ZaraLexer().tokenize(zara_source)
    ast = RecursiveDescentParser(tokens).parse()
    tac = OOPCompiler().compile_program(ast)
    asm_output = X86CodeGenerator().generate(tac)

    print("=== GENERATED x86-64 ASSEMBLY ===")
    print(asm_output)
