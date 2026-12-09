from dataclasses import dataclass
from typing import Any, List, Optional
from lexer import Token, ZaraLexer


# --- AST Node Definitions ---
class ASTNode:
    pass


@dataclass
class Program(ASTNode):
    statements: List[ASTNode]


@dataclass
class VarDecl(ASTNode):
    var_type: str
    name: str
    initializer: Optional[ASTNode] = None
    element_type: Optional[str] = None
    size: Optional[int] = None


@dataclass
class FuncDecl(ASTNode):
    return_type: str
    name: str
    params: List[tuple]  # [(type, name), ...]
    body: List[ASTNode]


@dataclass
class ClassDecl(ASTNode):
    name: str
    parent: Optional[str]
    members: List[ASTNode]


@dataclass
class AssignStmt(ASTNode):
    target: str
    value: ASTNode


@dataclass
class IfStmt(ASTNode):
    condition: ASTNode
    then_branch: List[ASTNode]
    else_branch: Optional[List[ASTNode]] = None


@dataclass
class DoWhileStmt(ASTNode):
    body: List[ASTNode]
    condition: ASTNode


@dataclass
class ForStmt(ASTNode):
    init: ASTNode
    condition: ASTNode
    update: ASTNode
    body: List[ASTNode]


@dataclass
class ReturnStmt(ASTNode):
    value: Optional[ASTNode]


@dataclass
class ExprStmt(ASTNode):
    expr: ASTNode


@dataclass
class BinaryOp(ASTNode):
    left: ASTNode
    op: str
    right: ASTNode


@dataclass
class Literal(ASTNode):
    value: Any
    literal_type: str


@dataclass
class Identifier(ASTNode):
    name: str


@dataclass
class CallExpr(ASTNode):
    callee: ASTNode
    args: List[ASTNode]


@dataclass
class MemberAccess(ASTNode):
    obj: ASTNode
    member: str


class ParseError(Exception):
    def __init__(self, message: str, token: Token):
        super().__init__(f"Syntax Error at line {token.line}, col {token.column} (near {token.value!r}): {message}")
        self.token = token


# --- Recursive Descent Parser ---
class RecursiveDescentParser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos = 0

    def current(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        tok = self.current()
        if tok.type != "EOF":
            self.pos += 1
        return tok

    def check(self, token_type: str, value: Optional[str] = None) -> bool:
        tok = self.current()
        if tok.type != token_type:
            return False
        if value is not None and tok.value != value:
            return False
        return True

    def match(self, token_type: str, value: Optional[str] = None) -> bool:
        if self.check(token_type, value):
            self.advance()
            return True
        return False

    def consume(self, token_type: str, message: str, value: Optional[str] = None) -> Token:
        if self.check(token_type, value):
            return self.advance()
        raise ParseError(message, self.current())

    def _consume_type_name(self, message: str) -> str:
        if self.check("TYPE") or self.check("IDENTIFIER"):
            return self.advance().value
        raise ParseError(message, self.current())

    def _is_var_declaration(self) -> bool:
        if self.check("TYPE"):
            return True
        # Class-typed variable declaration: e.g., Sensor s = new Sensor();
        if (
            self.check("IDENTIFIER")
            and self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1].type == "IDENTIFIER"
        ):
            return True
        return False

    # --- Top-Level Rules ---
    def parse(self) -> Program:
        statements = []
        while not self.check("EOF"):
            statements.append(self.declaration())
        return Program(statements)

    def declaration(self) -> ASTNode:
        if self.match("KEYWORD", "class"):
            return self.class_declaration()
        if self.match("KEYWORD", "func"):
            return self.func_declaration()
        if self._is_var_declaration():
            return self.var_declaration()
        return self.statement()

    def class_declaration(self) -> ClassDecl:
        name = self.consume("IDENTIFIER", "Expected class name.").value
        parent = None
        if self.match("KEYWORD", "inherits"):
            parent = self.consume("IDENTIFIER", "Expected superclass name after 'inherits'.").value
        self.consume("LBRACE", "Expected '{' before class body.")
        members = []
        while not self.check("RBRACE") and not self.check("EOF"):
            if self.match("KEYWORD", "func"):
                members.append(self.func_declaration())
            elif self._is_var_declaration():
                members.append(self.var_declaration())
            else:
                raise ParseError("Only fields and methods allowed inside class body.", self.current())
        self.consume("RBRACE", "Expected '}' after class body.")
        return ClassDecl(name, parent, members)

    def func_declaration(self) -> FuncDecl:
        ret_type = self._consume_type_name("Expected return type after 'func'.")
        name = self.consume("IDENTIFIER", "Expected function name.").value
        self.consume("LPAREN", "Expected '(' after function name.")
        params = []
        if not self.check("RPAREN"):
            while True:
                p_type = self._consume_type_name("Expected parameter type.")
                p_name = self.consume("IDENTIFIER", "Expected parameter name.").value
                params.append((p_type, p_name))
                if not self.match("COMMA"):
                    break
        self.consume("RPAREN", "Expected ')' after parameters.")
        body = self.block()
        return FuncDecl(ret_type, name, params, body)

    def var_declaration(self) -> VarDecl:
        var_type = self._consume_type_name("Expected type name in variable declaration.")
        name = self.consume("IDENTIFIER", "Expected variable identifier.").value

        # Handle array declaration: array arr[5] of int;
        if var_type == "array":
            self.consume("LBRACKET", "Expected '[' for array size.")
            size_tok = self.consume("INT_LITERAL", "Expected integer size for array.")
            self.consume("RBRACKET", "Expected ']' after array size.")
            self.consume("KEYWORD", "Expected 'of' in array declaration.", value="of")
            elem_type = self._consume_type_name("Expected element type for array.")
            self.consume("SEMICOLON", "Expected ';' after array declaration.")
            return VarDecl(var_type, name, element_type=elem_type, size=int(size_tok.value))

        # Handle stack declaration: stack s of string;
        if var_type == "stack":
            self.consume("KEYWORD", "Expected 'of' in stack declaration.", value="of")
            elem_type = self._consume_type_name("Expected element type for stack.")
            self.consume("SEMICOLON", "Expected ';' after stack declaration.")
            return VarDecl(var_type, name, element_type=elem_type)

        # Standard scalar or object declaration: int x = 10; / Sensor s = new Sensor();
        initializer = None
        if self.match("ASSIGN"):
            initializer = self.expression()
        self.consume("SEMICOLON", "Expected ';' after variable declaration.")
        return VarDecl(var_type, name, initializer=initializer)

    # --- Statements ---
    def statement(self) -> ASTNode:
        if self.match("KEYWORD", "if"):
            return self.if_statement()
        if self.match("KEYWORD", "do"):
            return self.do_while_statement()
        if self.match("KEYWORD", "for"):
            return self.for_statement()
        if self.match("KEYWORD", "return"):
            return self.return_statement()

        # Check assignment: IDENTIFIER '=' expression ';'
        if self.check("IDENTIFIER") and self.pos + 1 < len(self.tokens) and self.tokens[self.pos + 1].type == "ASSIGN":
            target = self.advance().value
            self.advance()  # consume '='
            val = self.expression()
            self.consume("SEMICOLON", "Expected ';' after assignment.")
            return AssignStmt(target, val)

        expr = self.expression()
        self.consume("SEMICOLON", "Expected ';' after expression.")
        return ExprStmt(expr)

    def block(self) -> List[ASTNode]:
        self.consume("LBRACE", "Expected '{' to start block.")
        stmts = []
        while not self.check("RBRACE") and not self.check("EOF"):
            stmts.append(self.declaration())
        self.consume("RBRACE", "Expected '}' to end block.")
        return stmts

    def if_statement(self) -> IfStmt:
        self.consume("LPAREN", "Expected '(' after 'if'.")
        cond = self.expression()
        self.consume("RPAREN", "Expected ')' after if condition.")
        then_branch = self.block()
        else_branch = None
        if self.match("KEYWORD", "else"):
            else_branch = self.block()
        return IfStmt(cond, then_branch, else_branch)

    def do_while_statement(self) -> DoWhileStmt:
        body = self.block()
        self.consume("KEYWORD", "Expected 'while' after do block.", value="while")
        self.consume("LPAREN", "Expected '(' after 'while'.")
        cond = self.expression()
        self.consume("RPAREN", "Expected ')' after while condition.")
        self.consume("SEMICOLON", "Expected ';' after do-while statement.")
        return DoWhileStmt(body, cond)

    def for_statement(self) -> ForStmt:
        self.consume("LPAREN", "Expected '(' after 'for'.")
        init = self.var_declaration() if self._is_var_declaration() else self.statement()
        cond = self.expression()
        self.consume("SEMICOLON", "Expected ';' after for-loop condition.")
        # Update clause (e.g., i = i - 1)
        target = self.consume("IDENTIFIER", "Expected identifier in for-loop update.").value
        self.consume("ASSIGN", "Expected '=' in for-loop update.")
        update_expr = self.expression()
        update = AssignStmt(target, update_expr)
        self.consume("RPAREN", "Expected ')' after for-loop clauses.")
        body = self.block()
        return ForStmt(init, cond, update, body)

    def return_statement(self) -> ReturnStmt:
        val = None
        if not self.check("SEMICOLON"):
            val = self.expression()
        self.consume("SEMICOLON", "Expected ';' after return statement.")
        return ReturnStmt(val)

    # --- Expressions (Lowest to Highest Precedence) ---
    def expression(self) -> ASTNode:
        return self.equality()

    def equality(self) -> ASTNode:
        expr = self.comparison()
        while self.match("EQ"):
            op = self.tokens[self.pos - 1].value
            right = self.comparison()
            expr = BinaryOp(expr, op, right)
        return expr

    def comparison(self) -> ASTNode:
        expr = self.term()
        while self.match("GT"):
            op = self.tokens[self.pos - 1].value
            right = self.term()
            expr = BinaryOp(expr, op, right)
        return expr

    def term(self) -> ASTNode:
        expr = self.factor()
        while self.match("SUB"):
            op = self.tokens[self.pos - 1].value
            right = self.factor()
            expr = BinaryOp(expr, op, right)
        return expr

    def factor(self) -> ASTNode:
        expr = self.postfix()
        while self.check("MUL") or self.check("DIV"):
            op = self.advance().value
            right = self.postfix()
            expr = BinaryOp(expr, op, right)
        return expr

    def postfix(self) -> ASTNode:
        expr = self.primary()
        while True:
            if self.match("LPAREN"):
                args = []
                if not self.check("RPAREN"):
                    while True:
                        args.append(self.expression())
                        if not self.match("COMMA"):
                            break
                self.consume("RPAREN", "Expected ')' after arguments.")
                expr = CallExpr(expr, args)
            elif self.match("DOT"):
                member = self.consume("IDENTIFIER", "Expected property or method name after '.'.").value
                expr = MemberAccess(expr, member)
            else:
                break
        return expr

    def primary(self) -> ASTNode:
        if self.match("INT_LITERAL"):
            return Literal(int(self.tokens[self.pos - 1].value), "int")
        if self.match("FLOAT_LITERAL"):
            return Literal(float(self.tokens[self.pos - 1].value), "float")
        if self.match("STRING_LITERAL"):
            return Literal(self.tokens[self.pos - 1].value.strip('"'), "string")
        if self.match("KEYWORD", "new"):
            cls_name = self.consume("IDENTIFIER", "Expected class name after 'new'.").value
            self.consume("LPAREN", "Expected '(' after class instantiation.")
            self.consume("RPAREN", "Expected ')' after class instantiation.")
            return CallExpr(Identifier(cls_name), [])
        if self.match("IDENTIFIER"):
            return Identifier(self.tokens[self.pos - 1].value)
        if self.match("LPAREN"):
            expr = self.expression()
            self.consume("RPAREN", "Expected ')' after grouped expression.")
            return expr
        raise ParseError("Expected expression.", self.current())


# --- Demonstration with Valid and Invalid Zara Programs ---
if __name__ == "__main__":
    valid_program = """
    class Engine {
        int power = 100;
        func int run(int load) {
            int status = 0;
            if (power > load) {
                status = power - load * 2;
            } else {
                status = 0;
            }
            for (int i = 5; i > 0; i = i - 1) {
                status = status - 1;
            }
            do {
                load = load - 1;
            } while (load > 0);
            return status;
        }
    }
    """

    invalid_program = """
    func int broken(int x) {
        if (x > 10 {
            return x;
        }
    }
    """

    lexer = ZaraLexer()

    print("=== VALID PROGRAM AST ===")
    tokens, _ = lexer.tokenize(valid_program)
    parser = RecursiveDescentParser(tokens)
    ast = parser.parse()
    for node in ast.statements:
        print(node)

    print("\n=== INVALID PROGRAM SYNTAX ERROR ===")
    bad_tokens, _ = lexer.tokenize(invalid_program)
    bad_parser = RecursiveDescentParser(bad_tokens)
    try:
        bad_parser.parse()
    except ParseError as e:
        print(e)