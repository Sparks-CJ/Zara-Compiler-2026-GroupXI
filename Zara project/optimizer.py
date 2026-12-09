import copy
from typing import Dict, List, Set, Tuple
from ir_tac import TACInstruction, TACGenerator
from lexer import ZaraLexer
from parser_rd import RecursiveDescentParser


class TACOptimizer:
    def __init__(self, instructions: List[TACInstruction]):
        self.instructions = copy.deepcopy(instructions)

    @staticmethod
    def _is_number(val: str) -> bool:
        if val is None:
            return False
        try:
            float(val)
            return True
        except ValueError:
            return False

    @staticmethod
    def _parse_number(val: str):
        return float(val) if "." in val else int(val)

    # --- Pass 1: Constant Folding & Constant Propagation ---
    def constant_folding_and_propagation(self, code: List[TACInstruction]) -> List[TACInstruction]:
        known_constants: Dict[str, str] = {}
        optimized: List[TACInstruction] = []

        for instr in code:
            # Reset constant tracking across basic block / label / call boundaries
            if instr.op in ("LABEL", "FUNC_BEGIN", "FUNC_END", "CALL", "VCALL"):
                known_constants.clear()
                optimized.append(instr)
                continue

            arg1 = known_constants.get(instr.arg1, instr.arg1) if instr.arg1 else None
            arg2 = known_constants.get(instr.arg2, instr.arg2) if instr.arg2 else None

            # Fold binary operations on numeric constants
            if instr.op in ("*", "/", "-", ">", "==") and self._is_number(arg1) and self._is_number(arg2):
                v1 = self._parse_number(arg1)
                v2 = self._parse_number(arg2)
                if instr.op == "*":
                    res_val = v1 * v2
                elif instr.op == "/":
                    if v2 == 0:
                        optimized.append(TACInstruction(instr.op, arg1, arg2, instr.result))
                        continue
                    res_val = v1 / v2 if isinstance(v1, float) or isinstance(v2, float) else v1 // v2
                elif instr.op == "-":
                    res_val = v1 - v2
                elif instr.op == ">":
                    res_val = 1 if v1 > v2 else 0
                elif instr.op == "==":
                    res_val = 1 if v1 == v2 else 0

                res_str = str(res_val)
                known_constants[instr.result] = res_str
                optimized.append(TACInstruction("ASSIGN", res_str, None, instr.result))
                continue

            # Track constant assignments
            if instr.op == "ASSIGN":
                if self._is_number(arg1):
                    known_constants[instr.result] = arg1
                elif instr.result in known_constants:
                    del known_constants[instr.result]
                optimized.append(TACInstruction("ASSIGN", arg1, None, instr.result))
                continue

            # Invalidate modified target if non-constant
            if instr.result and instr.result in known_constants:
                del known_constants[instr.result]

            optimized.append(TACInstruction(instr.op, arg1, arg2, instr.result))

        return optimized

    # --- Pass 2: Loop-Invariant Code Motion (LICM) ---
    def loop_invariant_code_motion(self, code: List[TACInstruction]) -> List[TACInstruction]:
        label_positions: Dict[str, int] = {
            instr.result: idx for idx, instr in enumerate(code) if instr.op == "LABEL"
        }

        # Find natural loops via backward jumps (jump target index < jump instruction index)
        loops: List[Tuple[int, int]] = []
        for idx, instr in enumerate(code):
            if instr.op in ("GOTO", "IF_TRUE", "IF_FALSE") and instr.result in label_positions:
                target_idx = label_positions[instr.result]
                if target_idx < idx:
                    loops.append((target_idx, idx))

        if not loops:
            return code

        # Process innermost loops first
        loops.sort(key=lambda r: (r[1] - r[0]))
        result_code = list(code)

        for start_idx, end_idx in loops:
            # Collect all variables/temporaries assigned inside the loop body
            assigned_counts: Dict[str, int] = {}
            for i in range(start_idx + 1, end_idx):
                res = result_code[i].result
                if res and result_code[i].op not in ("LABEL", "GOTO", "IF_FALSE", "IF_TRUE"):
                    assigned_counts[res] = assigned_counts.get(res, 0) + 1

            hoisted: List[TACInstruction] = []
            remaining: List[TACInstruction] = []

            for i in range(start_idx + 1, end_idx):
                instr = result_code[i]
                is_pure_expr = instr.op in ("*", "/", "-", ">", "==", "ASSIGN")
                res = instr.result

                # Hoist if pure expression, assigned once in loop, and operands are loop-invariant
                if (
                    is_pure_expr
                    and res
                    and assigned_counts.get(res, 0) == 1
                    and (instr.arg1 is None or instr.arg1 not in assigned_counts)
                    and (instr.arg2 is None or instr.arg2 not in assigned_counts)
                ):
                    hoisted.append(instr)
                else:
                    remaining.append(instr)

            if hoisted:
                result_code = (
                    result_code[:start_idx]
                    + hoisted
                    + [result_code[start_idx]]
                    + remaining
                    + result_code[end_idx:]
                )
                break  # Re-index labels on next fixed-point iteration

        return result_code

    # --- Pass 3: Dead Code Elimination (DCE) ---
    def dead_code_elimination(self, code: List[TACInstruction]) -> List[TACInstruction]:
        used_vars: Set[str] = set()

        for instr in code:
            if instr.op in ("RETURN", "PARAM", "IF_FALSE", "IF_TRUE", "SET_VTABLE"):
                if instr.arg1:
                    used_vars.add(instr.arg1)
            elif instr.op in ("ASSIGN", "*", "/", "-", ">", "==", "GET_FIELD", "LOAD_FIELD"):
                if instr.arg1:
                    used_vars.add(instr.arg1)
                if instr.arg2:
                    used_vars.add(instr.arg2)
            elif instr.op == "STORE_FIELD":
                if instr.arg1:
                    used_vars.add(instr.arg1)
                if instr.result:
                    used_vars.add(instr.result)
            elif instr.op == "CALL":
                if instr.arg1:
                    used_vars.add(instr.arg1)
            elif instr.op == "VCALL":
                if instr.arg1:
                    used_vars.add(instr.arg1.split(".")[0])

        optimized: List[TACInstruction] = []
        for instr in code:
            # Never remove side-effecting instructions, vtables, heap ops, or control flow
            if instr.op in (
                "CALL", "VCALL", "VTABLE", "ALLOC_ARR", "ALLOC_STACK",
                "NEW_OBJ", "ALLOC_OBJ", "SET_VTABLE", "STORE_FIELD",
                "LABEL", "GOTO", "IF_FALSE", "IF_TRUE",
                "FUNC_BEGIN", "FUNC_END", "PARAM", "RETURN"
            ):
                optimized.append(instr)
            elif instr.result and instr.result in used_vars:
                optimized.append(instr)

        return optimized

    def optimize(self) -> List[TACInstruction]:
        current = self.instructions
        for _ in range(5):  # Iterate to fixed point
            prev_dump = [str(i) for i in current]
            current = self.constant_folding_and_propagation(current)
            current = self.loop_invariant_code_motion(current)
            current = self.dead_code_elimination(current)
            if [str(i) for i in current] == prev_dump:
                break
        return current


# --- Demonstration: Before vs. After Optimization ---
if __name__ == "__main__":
    sample_zara = """
    func int compute_loop(int limit, int rate) {
        int base = 10 * 5 - 2;
        int dead_temp = 99 * 4;
        int total = 0;

        for (int i = limit; i > 0; i = i - 1) {
            int invariant_step = rate * 4;
            total = total - invariant_step;
        }
        return total;
    }
    """

    lexer = ZaraLexer()
    tokens, _ = lexer.tokenize(sample_zara)
    ast = RecursiveDescentParser(tokens).parse()

    unoptimized_tac = TACGenerator().generate(ast)
    optimized_tac = TACOptimizer(unoptimized_tac).optimize()

    print("=== BEFORE OPTIMIZATION (RAW TAC) ===")
    for instr in unoptimized_tac:
        print(instr)

    print("\n=== AFTER OPTIMIZATION (CONSTANT FOLDING + LICM + DCE) ===")
    for instr in optimized_tac:
        print(instr)

    print(f"\nInstruction count reduced from {len(unoptimized_tac)} to {len(optimized_tac)}.")