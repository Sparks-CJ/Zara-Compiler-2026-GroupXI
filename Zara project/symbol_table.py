from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Symbol:
    name: str
    symbol_type: str          # 'int', 'float', 'string', 'array', 'stack', 'func', 'class'
    kind: str                 # 'variable', 'parameter', 'function', 'class'
    scope_level: int
    value: Any = None
    # Extra metadata for arrays, stacks, and functions
    element_type: Optional[str] = None
    size: Optional[int] = None
    params: List[tuple] = field(default_factory=list)  # [(param_name, param_type), ...]
    return_type: Optional[str] = None


class Scope:
    def __init__(self, scope_name: str, level: int, parent: Optional['Scope'] = None):
        self.scope_name = scope_name
        self.level = level
        self.parent = parent
        self.symbols: Dict[str, Symbol] = {}

    def insert(self, symbol: Symbol) -> bool:
        if symbol.name in self.symbols:
            raise ValueError(f"Semantic Error: '{symbol.name}' already declared in scope '{self.scope_name}'.")
        self.symbols[symbol.name] = symbol
        return True

    def lookup_local(self, name: str) -> Optional[Symbol]:
        return self.symbols.get(name)

    def lookup(self, name: str) -> Optional[Symbol]:
        if name in self.symbols:
            return self.symbols[name]
        if self.parent:
            return self.parent.lookup(name)
        return None


class SymbolTable:
    def __init__(self):
        self.current_scope = Scope("global", level=0)
        self.all_scopes: List[Scope] = [self.current_scope]

    def enter_scope(self, name: str):
        new_scope = Scope(name, level=self.current_scope.level + 1, parent=self.current_scope)
        self.current_scope = new_scope
        self.all_scopes.append(new_scope)

    def exit_scope(self):
        if self.current_scope.parent is None:
            raise RuntimeError("Cannot exit global scope.")
        self.current_scope = self.current_scope.parent

    def add_symbol(self, name: str, symbol_type: str, kind: str = "variable", **kwargs) -> Symbol:
        sym = Symbol(
            name=name,
            symbol_type=symbol_type,
            kind=kind,
            scope_level=self.current_scope.level,
            **kwargs
        )
        self.current_scope.insert(sym)
        return sym

    def update_symbol(self, name: str, value: Any) -> bool:
        sym = self.current_scope.lookup(name)
        if not sym:
            raise NameError(f"Semantic Error: Undeclared identifier '{name}'.")
        sym.value = value
        return True

    def retrieve_symbol(self, name: str) -> Optional[Symbol]:
        return self.current_scope.lookup(name)

    def dump(self):
        print("=== ZARA SYMBOL TABLE DUMP ===")
        for scope in self.all_scopes:
            print(f"\nScope: {scope.scope_name} (Level {scope.level})")
            print("-" * 55)
            if not scope.symbols:
                print("  <empty>")
            for name, sym in scope.symbols.items():
                extra = ""
                if sym.symbol_type == "array":
                    extra = f" | elem={sym.element_type}, size={sym.size}"
                elif sym.symbol_type == "stack":
                    extra = f" | elem={sym.element_type}"
                elif sym.kind == "function":
                    extra = f" | returns={sym.return_type}, params={sym.params}"
                print(f"  {name:<12} | type={sym.symbol_type:<8} | kind={sym.kind:<10} | val={sym.value}{extra}")


# --- Demonstration with a Sample Zara Program ---
if __name__ == "__main__":
    # Sample Zara Program:
    # int counter = 10;
    # float ratio = 2.5;
    # string title = "ZaraCompiler";
    # array scores[5] of int;
    # stack history of string;
    #
    # func int compute(int a, float b) {
    #     int local_res = 0;
    #     counter = 20;
    # }

    st = SymbolTable()

    # Global declarations
    st.add_symbol("counter", "int", value=10)
    st.add_symbol("ratio", "float", value=2.5)
    st.add_symbol("title", "string", value="ZaraCompiler")
    st.add_symbol("scores", "array", element_type="int", size=5)
    st.add_symbol("history", "stack", element_type="string")

    # Function declaration in global scope
    st.add_symbol(
        "compute",
        "func",
        kind="function",
        return_type="int",
        params=[("a", "int"), ("b", "float")]
    )

    # Enter function scope
    st.enter_scope("func:compute")
    st.add_symbol("a", "int", kind="parameter")
    st.add_symbol("b", "float", kind="parameter")
    st.add_symbol("local_res", "int", value=0)

    # Update a global variable from inside local scope
    st.update_symbol("counter", 20)

    # Retrieve check
    retrieved = st.retrieve_symbol("title")
    print(f"Retrieved '{retrieved.name}': value={retrieved.value}, type={retrieved.symbol_type}\n")

    st.exit_scope()
    st.dump()