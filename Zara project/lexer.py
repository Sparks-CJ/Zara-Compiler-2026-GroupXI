import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Token:
    type: str
    value: str
    line: int
    column: int

    def __repr__(self):
        return f"Token({self.type:<15}, {self.value!r:<15}, line={self.line}, col={self.column})"


class LexicalError(Exception):
    def __init__(self, message: str, line: int, column: int):
        super().__init__(f"Lexical Error at line {line}, column {column}: {message}")
        self.line = line
        self.column = column


class ZaraLexer:
    DATA_TYPES = {"int", "float", "string", "array", "stack"}
    KEYWORDS = {
        "if", "else", "do", "while", "for",
        "func", "return", "class", "inherits", "new",
        "of"
    }

    # Ordered token specification (most specific patterns first)
    TOKEN_SPEC = [
        ("COMMENT",        r"//[^\n]*"),
        ("STRING_LITERAL", r'"[^"\n]*"'),
        ("UNTERM_STRING",  r'"[^"\n]*'),             # Catch unclosed strings
        ("FLOAT_LITERAL",  r"\d+\.\d+"),
        ("INT_LITERAL",    r"\d+"),
        ("EQ",             r"=="),                    # Must come before ASSIGN (=)
        ("ASSIGN",         r"="),
        ("MUL",            r"\*"),
        ("DIV",            r"/"),
        ("SUB",            r"-"),
        ("GT",             r">"),
        ("LPAREN",         r"\("),
        ("RPAREN",         r"\)"),
        ("LBRACE",         r"\{"),
        ("RBRACE",         r"\}"),
        ("LBRACKET",       r"\["),
        ("RBRACKET",       r"\]"),
        ("SEMICOLON",      r";"),
        ("COMMA",          r","),
        ("DOT",            r"\."),
        ("ID",             r"[A-Za-z_][A-Za-z0-9_]*"),
        ("NEWLINE",        r"\n"),
        ("SKIP",           r"[ \t\r]+"),
        ("MISMATCH",       r"."),                      # Any unrecognized character
    ]

    def __init__(self):
        parts = [f"(?P<{name}>{pattern})" for name, pattern in self.TOKEN_SPEC]
        self.master_regex = re.compile("|".join(parts))

    def tokenize(self, code: str) -> Tuple[List[Token], List[LexicalError]]:
        tokens: List[Token] = []
        errors: List[LexicalError] = []
        line_num = 1
        line_start = 0

        for match in self.master_regex.finditer(code):
            kind = match.lastgroup
            value = match.group()
            column = match.start() - line_start + 1

            if kind == "NEWLINE":
                line_num += 1
                line_start = match.end()
            elif kind in ("SKIP", "COMMENT"):
                continue
            elif kind == "ID":
                if value in self.DATA_TYPES:
                    tokens.append(Token("TYPE", value, line_num, column))
                elif value in self.KEYWORDS:
                    tokens.append(Token("KEYWORD", value, line_num, column))
                else:
                    tokens.append(Token("IDENTIFIER", value, line_num, column))
            elif kind == "UNTERM_STRING":
                errors.append(LexicalError("Unterminated string literal", line_num, column))
            elif kind == "MISMATCH":
                errors.append(LexicalError(f"Unexpected character {value!r}", line_num, column))
            else:
                tokens.append(Token(kind, value, line_num, column))

        tokens.append(Token("EOF", "", line_num, len(code) - line_start + 1))
        return tokens, errors


# --- Demonstration with Valid and Invalid Zara Programs ---
if __name__ == "__main__":
    valid_zara = """
    // Sample valid Zara program
    class Calculator {
        func int compute(int x, float rate) {
            int result = 10;
            array items[5] of int;
            stack history of string;

            if (x > 5) {
                result = x * 2 - 1;
            } else {
                result = x / 2;
            }

            do {
                x = x - 1;
            } while (x == 0);

            return result;
        }
    }
    """

    invalid_zara = """
    int a = 10 @ 5;
    string msg = "Unclosed string literal
    float b = 3.14;
    """

    lexer = ZaraLexer()

    print("=== VALID PROGRAM TOKENS ===")
    tokens, errors = lexer.tokenize(valid_zara)
    for tok in tokens:
        print(tok)
    print(f"Errors found: {len(errors)}\n")

    print("=== INVALID PROGRAM LEXICAL ERROR DETECTION ===")
    tokens_err, errors_err = lexer.tokenize(invalid_zara)
    for err in errors_err:
        print(err)
