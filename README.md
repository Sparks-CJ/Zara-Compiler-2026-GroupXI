# Zara Programming Language Compiler (2026)

A multi-phase compiler for the **Zara** programming language implemented in Python, covering symbol table management, lexical analysis, top-down and bottom-up parsing, semantic analysis, syntax-directed translation, Three-Address Code (TAC) optimization, object-oriented vtable lowering, x86-64 assembly generation, and error recovery.

## Group Members
1. [Tracy Ndiritu] - [C026-01-0783/2024] 
2. [Collins Kinyua] - [C026-01-0778/2024] 
3. [Milda Milenjia] - [C026-01-0757/2024] 
4. [Celestine Jepkemboi] - [C026-01-0796] 

## Supported Language Features
* **Data Types:** `int`, `float`, `string`, `array`, `stack`
* **Operators:** `=` (assignment), `*`, `/`, `-`, `>`, `==`
* **Control Flow:** `if-else`, `for` loops, `do-while` loops
* **Subprograms & OOP:** Functions (`func`), classes (`class`), single inheritance (`inherits`), object instantiation (`new`), field offsets, and dynamic method dispatch (vtables)

## Repository Structure
| File | Phase | Description |
| :--- | :--- | :--- |
| `symbol_table.py` | Phase 1 | Scoped symbol table supporting variables, arrays, stacks, functions, and classes |
| `lexer.py` | Phase 2 | Regex-based lexical analyzer with line/column tracking and error reporting |
| `parser_rd.py` | Phase 3 | Top-down recursive descent parser and AST builder |
| `parser_lr.py` | Phase 4 | Bottom-up SLR(1) parser generator with Shift/Reduce conflict detection and resolution |
| `semantic_analyzer.py` | Phase 5 | Type checker, scope verifier, and array/stack/method validator |
| `ir_tac.py` | Phase 6–7 | Syntax-directed translator emitting Three-Address Code (TAC) |
| `optimizer.py` | Phase 8 | Constant folding/propagation, loop-invariant code motion (LICM), and dead code elimination |
| `oop_compiler.py` | Phase 9 | Class memory layout, inheritance resolution, vtable generation, and virtual calls |
| `codegen.py` | Phase 10 | x86-64 assembly code generator (Intel syntax) |
| `zara_compiler.py` | Phase 11 | Full end-to-end compiler driver with panic-mode syntax error recovery |

## Setup & Execution
Requires **Python 3.10+** (standard library only, no third-party packages required).

```bash
# Run individual phases
python symbol_table.py
python lexer.py
python parser_rd.py
python parser_lr.py
python semantic_analyzer.py
python ir_tac.py
python optimizer.py
python oop_compiler.py
python codegen.py

# Run the complete end-to-end compiler pipeline
python zara_compiler.py
