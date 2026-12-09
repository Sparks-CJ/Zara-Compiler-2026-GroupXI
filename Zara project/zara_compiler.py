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

                # Phase 6: Target Machine Code Generation (x86-64)
        print("\n[Phase 6] Generating x86-64 Assembly...")
        codegen = X86CodeGenerator()
        assembly_output = codegen.generate(opt_tac)
        
        if show_asm:
            print("\n--- GENERATED x86-64 ASSEMBLY ---")
            print(assembly_output)

        print("\n" + "=" * 65)
        print("COMPILATION SUCCESSFUL!")
        print("=" * 65)
        return True


# --- Demonstration: Full Compilation Pipeline ---
if __name__ == "__main__":
    
    # A sample Zara program that tests classes, inheritance, loops, and math
    sample_program = """
    
    class Vehicle {
        int speed;
        func int get_speed() {
            return speed;
        }
    }

    func int calculate(int x) {
        int total = 0;
        for (int i = 5; i > 0; i = i - 1) {
            total = total - x * 2; 
        }
        return total;
    }

    Vehicle v = new Vehicle();
    int result = calculate(10);
    """

    driver = ZaraCompilerDriver()
    
    # Run the full pipeline and print the IR and Assembly
    success = driver.compile(sample_program, show_ir=True, show_asm=True)
    
    if not success:
        print("\nCompilation failed. Check the errors above.")
        