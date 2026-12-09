from typing import List, Tuple
from lexer import Token, ZaraLexer, LexicalError
from parser_rd import (
    ASTNode, Program, ParseError, RecursiveDescentParser
)
from semantic_analyzer import SemanticAnalyzer
from oop_compiler import OOPCompiler, format_oop_tac
from optimizer import TACOptimizer
from codegen import X86CodeGenerator


class RecoveringParser(RecursiveDescentParser):
    """
    Extends RecursiveDescentParser with Panic-Mode Error Recovery.
    Instead of aborting on the first syntax error, it records the error
    and synchronizes at statement/block boundaries (';', '}', or keywords).
    """
    SYNC_KEYWORDS = {"if", "for", "do", "func", "class", "return"}

    def __init__(self, tokens: List[Token]):
        super().__init__(tokens)
        self.syntax_errors: List[ParseError] = []

    def synchronize(self):
        while not self.check("EOF"):
            if self.tokens[self.pos - 1].type == "SEMICOLON":
                return
            if self.check("RBRACE"):
                self.advance()
                return
            if self.check("TYPE") or (self.check("KEYWORD") and self.current().value in self.SYNC_KEYWORDS):
                return
            self.advance()

    def parse(self) -> Tuple[Program, List[ParseError]]:
        statements: List[ASTNode] = []
        while not self.check("EOF"):
            try:
                statements.append(self.declaration())
            except ParseError as err:
                self.syntax_errors.append(err)
                self.synchronize()
        return Program(statements), self.syntax_errors

    def block(self) -> List[ASTNode]:
        self.consume("LBRACE", "Expected '{' to start block.")
        stmts: List[ASTNode] = []
        while not self.check("RBRACE") and not self.check("EOF"):
            try:
                stmts.append(self.declaration())
            except ParseError as err:
                self.syntax_errors.append(err)
                self.synchronize()
        self.consume("RBRACE", "Expected '}' to end block.")
        return stmts


class ZaraCompilerDriver:
    def __init__(self):
        self.lexer = ZaraLexer()

    def compile(self, source_code: str, show_ir: bool = True, show_asm: bool = True) -> bool:
        print("=" * 65)
        print("ZARA COMPILER v1.0 - FULL COMPILATION PIPELINE")
        print("=" * 65)

        # Phase 1: Lexical Analysis
        tokens, lex_errors = self.lexer.tokenize(source_code)
        if lex_errors:
            print(f"\n[Phase 1: Lexical Analysis] Found {len(lex_errors)} error(s):")
            for err in lex_errors:
                print(f"  ✖ {err}")

        # Phase 2: Syntax Analysis with Panic-Mode Recovery
        parser = RecoveringParser(tokens)
        ast, syn_errors = parser.parse()
        if syn_errors:
            print(f"\n[Phase 2: Syntax Analysis] Found {len(syn_errors)} error(s):")
            for err in syn_errors:
                print(f"  ✖ {err}")

        # Abort before semantic/IR passes if syntax is broken
        if lex_errors or syn_errors:
            print("\nCompilation halted due to front-end lexical/syntax errors.")
            return False

        print("[Phase 1 & 2] Lexical & Syntax Analysis succeeded.")

        # Phase 3: Semantic Analysis & Symbol Table Validation
        analyzer = SemanticAnalyzer()
        sem_ok = analyzer.analyze(ast)
        if not sem_ok:
            print(f"\n[Phase 3: Semantic Analysis] Found {len(analyzer.errors)} error(s):")
            for err in analyzer.errors:
                print(f"  ✖ {err}")
            print("\nCompilation halted due to semantic errors.")
            return False

        print("[Phase 3] Semantic Analysis & Type Checking succeeded.")

        # Phase 4: OOP Lowering & Three-Address Code (TAC) Generation
        oop_compiler = OOPCompiler()
        raw_tac = oop_compiler.compile_program(ast)
        print(f"[Phase 4] Generated {len(raw_tac)} TAC instructions.")

        # Phase 5: Code Optimization (Constant Folding, LICM, Dead Code Elimination)
        optimizer = TACOptimizer(raw_tac)
        opt_tac = optimizer.optimize()
        print(f"[Phase 5] Optimized TAC to {len(opt_tac)} instructions.")

        if show_ir:
            print("\n--- OPTIMIZED THREE-ADDRESS CODE ---")
            for instr in opt_tac:
                print(format_oop_tac(instr))

        # Phase 6: Target Machine Code Generation (x86-64 Assembly)
        codegen = X86CodeGenerator()
        assembly = codegen.generate(opt_tac)
        print("\n[Phase 6] Target x86-64 Assembly generation succeeded.")

        if show_asm:
            print("\n--- GENERATED TARGET ASSEMBLY (x86-64) ---")
            print(assembly)

        print("\n✔ COMPILATION COMPLETED SUCCESSFULLY.")
        return True


# --- Demonstration: Valid End-to-End Build vs. Multi-Error Recovery ---
if __name__ == "__main__":
    driver = ZaraCompilerDriver()

    # 1. Complete, Valid Zara Program exercising OOP, Loops, Conditionals, Arrays, Stacks & Optimization
    valid_program = """
    class Device {
        int id;
        func int status() {
            return 1;
        }
    }

    class Sensor inherits Device {
        int threshold;
        func int status() {
            return 200;
        }
        func int calibrate(int limit) {
            int scale = 5 * 4;
            int unused_var = 99 * 99;
            int acc = 0;

            for (int i = limit; i > 0; i = i - 1) {
                int step = scale - 2;
                acc = acc - step;
            }

            if (acc == 0) {
                acc = 1;
            } else {
                acc = acc / 2;
            }
            return acc;
        }
    }

    Sensor s = new Sensor();
    int st = s.status();
    int cal = s.calibrate(3);
    """

    print("\n>>> TEST 1: FULL VALID PROGRAM COMPILATION <<<")
    driver.compile(valid_program, show_ir=True, show_asm=True)

    # 2. Program with Multiple Lexical & Syntax Errors (Tests Panic-Mode Recovery)
    broken_syntax_program = """
    int a = 10 @ 2;
    func int test_recovery(int x) {
        int y = (x * 2;
        if (x > 5) {
            x = x - 1;
        }
        int z = 100 / ;
        return x;
    }
    """

    print("\n>>> TEST 2: LEXICAL + PANIC-MODE SYNTAX RECOVERY <<<")
    driver.compile(broken_syntax_program, show_ir=False, show_asm=False)

    # 3. Program with Multiple Semantic Errors
    broken_semantic_program = """
    func int bad_types(int count) {
        string label = "Zara";
        int fail1 = label - 5;
        stack nums of int;
        nums.push("wrong_type");
        unknown_var = 42;
        return "not_an_int";
    }
    """

    print("\n>>> TEST 3: SEMANTIC ERROR REPORTING <<<")
    driver.compile(broken_semantic_program, show_ir=False, show_asm=False)