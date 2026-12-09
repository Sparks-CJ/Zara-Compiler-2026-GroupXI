from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple
from lexer import Token, ZaraLexer


@dataclass(frozen=True)
class Production:
    id: int
    lhs: str
    rhs: Tuple[str, ...]

    def __repr__(self):
        rhs_str = " ".join(self.rhs) if self.rhs else "ε"
        return f"({self.id}) {self.lhs} -> {rhs_str}"


@dataclass(frozen=True)
class LR0Item:
    prod: Production
    dot: int

    def next_symbol(self) -> Optional[str]:
        return self.prod.rhs[self.dot] if self.dot < len(self.prod.rhs) else None

    def advance(self) -> 'LR0Item':
        return LR0Item(self.prod, self.dot + 1)

    def __repr__(self):
        rhs = list(self.prod.rhs)
        rhs.insert(self.dot, "•")
        return f"{self.prod.lhs} -> {' '.join(rhs)}"


class SLRParser:
    # Precedence table: higher integer = tighter binding
    PRECEDENCE = {
        "EQ": 1,
        "GT": 2,
        "SUB": 3,
        "MUL": 4,
        "DIV": 4,
        "else": 5,  # Ensures 'else' shifts over reducing matched/unmatched 'if'
    }

    def __init__(self, productions: List[Tuple[str, List[str]]], start_symbol: str):
        self.start_symbol = start_symbol
        self.augmented_start = start_symbol + "'"
        self.productions: List[Production] = [
            Production(0, self.augmented_start, (start_symbol,))
        ]
        for idx, (lhs, rhs) in enumerate(productions, start=1):
            self.productions.append(Production(idx, lhs, tuple(rhs)))

        self.non_terminals: Set[str] = {p.lhs for p in self.productions}
        self.terminals: Set[str] = set()
        for p in self.productions:
            for sym in p.rhs:
                if sym not in self.non_terminals:
                    self.terminals.add(sym)
        self.terminals.add("EOF")

        self.first_sets = self._compute_first()
        self.follow_sets = self._compute_follow()
        self.states: List[FrozenSet[LR0Item]] = []
        self.transitions: Dict[Tuple[int, str], int] = {}
        self.action_table: Dict[Tuple[int, str], Tuple[str, int]] = {}
        self.goto_table: Dict[Tuple[int, str], int] = {}
        self.conflicts: List[str] = []

        self._build_lr0_automaton()
        self._build_slr_table()

    def _compute_first(self) -> Dict[str, Set[str]]:
        first: Dict[str, Set[str]] = {nt: set() for nt in self.non_terminals}
        for t in self.terminals:
            first[t] = {t}

        changed = True
        while changed:
            changed = False
            for p in self.productions:
                if not p.rhs:
                    continue
                first_sym = p.rhs[0]
                before = len(first[p.lhs])
                first[p.lhs].update(first[first_sym])
                if len(first[p.lhs]) > before:
                    changed = True
        return first

    def _compute_follow(self) -> Dict[str, Set[str]]:
        follow: Dict[str, Set[str]] = {nt: set() for nt in self.non_terminals}
        follow[self.augmented_start].add("EOF")
        follow[self.start_symbol].add("EOF")

        changed = True
        while changed:
            changed = False
            for p in self.productions:
                for i, sym in enumerate(p.rhs):
                    if sym in self.non_terminals:
                        before = len(follow[sym])
                        if i + 1 < len(p.rhs):
                            next_sym = p.rhs[i + 1]
                            follow[sym].update(self.first_sets[next_sym])
                        else:
                            follow[sym].update(follow[p.lhs])
                        if len(follow[sym]) > before:
                            changed = True
        return follow

    def _closure(self, items: Set[LR0Item]) -> FrozenSet[LR0Item]:
        closure_set = set(items)
        changed = True
        while changed:
            changed = False
            new_items = set()
            for item in closure_set:
                nxt = item.next_symbol()
                if nxt in self.non_terminals:
                    for p in self.productions:
                        if p.lhs == nxt:
                            candidate = LR0Item(p, 0)
                            if candidate not in closure_set:
                                new_items.add(candidate)
            if new_items:
                closure_set.update(new_items)
                changed = True
        return frozenset(closure_set)

    def _goto(self, state: FrozenSet[LR0Item], symbol: str) -> FrozenSet[LR0Item]:
        moved = {item.advance() for item in state if item.next_symbol() == symbol}
        return self._closure(moved) if moved else frozenset()

    def _build_lr0_automaton(self):
        start_item = LR0Item(self.productions[0], 0)
        initial_state = self._closure({start_item})
        self.states = [initial_state]
        state_map = {initial_state: 0}

        queue = [initial_state]
        symbols = list(self.terminals - {"EOF"}) + list(self.non_terminals - {self.augmented_start})

        while queue:
            curr = queue.pop(0)
            curr_id = state_map[curr]
            for sym in symbols:
                nxt_state = self._goto(curr, sym)
                if not nxt_state:
                    continue
                if nxt_state not in state_map:
                    state_map[nxt_state] = len(self.states)
                    self.states.append(nxt_state)
                    queue.append(nxt_state)
                self.transitions[(curr_id, sym)] = state_map[nxt_state]

    def _resolve_conflict(self, state_id: int, lookahead: str, existing: Tuple[str, int], incoming: Tuple[str, int]) -> Tuple[str, int]:
        # Specifically handle Shift/Reduce conflicts using operator precedence & associativity
        if existing[0] == "SHIFT" and incoming[0] == "REDUCE":
            shift_act, reduce_act = existing, incoming
        elif existing[0] == "REDUCE" and incoming[0] == "SHIFT":
            reduce_act, shift_act = existing, incoming
        else:
            self.conflicts.append(f"State {state_id} on '{lookahead}': Unresolved {existing} vs {incoming}")
            return existing

        prod = self.productions[reduce_act[1]]
        prod_ops = [sym for sym in prod.rhs if sym in self.PRECEDENCE]
        prod_prec = self.PRECEDENCE[prod_ops[-1]] if prod_ops else 0
        look_prec = self.PRECEDENCE.get(lookahead, 0)

        if look_prec > prod_prec:
            resolution = f"SHIFT (lookahead '{lookahead}' binds tighter than {prod})"
            chosen = shift_act
        else:
            resolution = f"REDUCE via {prod} (left-associative / higher precedence)"
            chosen = reduce_act

        self.conflicts.append(
            f"Shift/Reduce Conflict in State {state_id} on '{lookahead}' between {shift_act} and {prod} -> Resolved: {resolution}"
        )
        return chosen

    def _build_slr_table(self):
        for state_id, state in enumerate(self.states):
            for (src, sym), dst in self.transitions.items():
                if src == state_id:
                    if sym in self.terminals:
                        self._set_action(state_id, sym, ("SHIFT", dst))
                    else:
                        self.goto_table[(state_id, sym)] = dst

            for item in state:
                if item.next_symbol() is None:
                    if item.prod.lhs == self.augmented_start:
                        self._set_action(state_id, "EOF", ("ACCEPT", 0))
                    else:
                        for term in self.follow_sets[item.prod.lhs]:
                            self._set_action(state_id, term, ("REDUCE", item.prod.id))

    def _set_action(self, state_id: int, term: str, action: Tuple[str, int]):
        key = (state_id, term)
        if key in self.action_table and self.action_table[key] != action:
            self.action_table[key] = self._resolve_conflict(state_id, term, self.action_table[key], action)
        else:
            self.action_table[key] = action

    def _map_token(self, tok: Token) -> str:
        if tok.type == "KEYWORD" and tok.value in {"if", "else", "do", "while"}:
            return tok.value
        if tok.type in {"INT_LITERAL", "FLOAT_LITERAL"}:
            return "NUM"
        if tok.type == "IDENTIFIER":
            return "ID"
        return tok.type

    def parse(self, tokens: List[Token], trace: bool = True) -> bool:
        state_stack = [0]
        symbol_stack: List[str] = []
        pos = 0

        if trace:
            print(f"{'STEP':<5} | {'STATE STACK':<22} | {'SYMBOL STACK':<28} | {'LOOKAHEAD':<12} | ACTION")
            print("-" * 95)

        step = 1
        while True:
            curr_state = state_stack[-1]
            tok = tokens[pos]
            lookahead = self._map_token(tok)
            action = self.action_table.get((curr_state, lookahead))

            if trace:
                print(f"{step:<5} | {str(state_stack):<22} | {' '.join(symbol_stack):<28} | {lookahead:<12} | {action}")
            step += 1

            if action is None:
                raise SyntaxError(f"SLR Parse Error at line {tok.line}, col {tok.column}: unexpected token {tok.value!r} ({lookahead})")

            kind, val = action
            if kind == "SHIFT":
                state_stack.append(val)
                symbol_stack.append(lookahead)
                pos += 1
            elif kind == "REDUCE":
                prod = self.productions[val]
                for _ in prod.rhs:
                    state_stack.pop()
                    symbol_stack.pop()
                goto_state = self.goto_table[(state_stack[-1], prod.lhs)]
                state_stack.append(goto_state)
                symbol_stack.append(prod.lhs)
            elif kind == "ACCEPT":
                if trace:
                    print("\nResult: INPUT ACCEPTED by SLR(1) Parser!")
                return True


# --- Demonstration: Ambiguous Grammar Conflict Detection & Shift-Reduce Trace ---
if __name__ == "__main__":
    # Intentionally unstratified Zara grammar to demonstrate real Shift/Reduce conflicts
    # for operator precedence (*, /, -, >, ==) and dangling-else conditionals/loops.
    zara_lr_grammar = [
        ("StmtList", ["StmtList", "Stmt"]),
        ("StmtList", ["Stmt"]),
        ("Stmt",     ["ID", "ASSIGN", "Expr", "SEMICOLON"]),
        ("Stmt",     ["if", "LPAREN", "Expr", "RPAREN", "Stmt"]),
        ("Stmt",     ["if", "LPAREN", "Expr", "RPAREN", "Stmt", "else", "Stmt"]),
        ("Stmt",     ["do", "LBRACE", "StmtList", "RBRACE", "while", "LPAREN", "Expr", "RPAREN", "SEMICOLON"]),
        ("Expr",     ["Expr", "EQ", "Expr"]),
        ("Expr",     ["Expr", "GT", "Expr"]),
        ("Expr",     ["Expr", "SUB", "Expr"]),
        ("Expr",     ["Expr", "MUL", "Expr"]),
        ("Expr",     ["Expr", "DIV", "Expr"]),
        ("Expr",     ["LPAREN", "Expr", "RPAREN"]),
        ("Expr",     ["ID"]),
        ("Expr",     ["NUM"]),
    ]

    slr = SLRParser(zara_lr_grammar, start_symbol="StmtList")

    print("=== DETECTED & RESOLVED SHIFT/REDUCE CONFLICTS ===")
    for conflict in slr.conflicts[:8]:
        print(" •", conflict)
    print(f"(Total conflicts resolved via precedence/associativity: {len(slr.conflicts)})\n")

    sample_code = """
    if (x > 5)
        if (y == 2)
            res = a - b * 3;
        else
            res = a / 2;
    """

    lexer = ZaraLexer()
    tokens, _ = lexer.tokenize(sample_code)
    slr.parse(tokens, trace=True)