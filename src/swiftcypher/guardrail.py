"""Two-tier deterministic Cypher guardrail:
Tier 1 (<5ms offline): antlr4-cypher AST syntax + read-only gate + placeholder/DoS gate +
                       (StartLabel)-[:REL_TYPE]->(EndLabel) directional & property whitelist.
Tier 2 (optional):     Live Neo4j Bolt `EXPLAIN` plan verification.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from antlr4 import CommonTokenStream, InputStream, Token
from antlr4.error.ErrorListener import ErrorListener
from antlr4_cypher import CypherLexer, CypherParser, CypherParserVisitor

from swiftcypher.schema import unescape_cypher_whitespace
from swiftcypher.schema_parser import GraphSchema, parse_graph_schema


def _unquote(raw: str) -> str:
    s = raw.strip()
    if s.startswith("`") and s.endswith("`") and len(s) >= 2:
        return s[1:-1].replace("``", "`")
    return s


class _SilentSyntaxErrorListener(ErrorListener):
    def __init__(self) -> None:
        super().__init__()
        self.errors: list[str] = []

    def syntaxError(self, recognizer: Any, offendingSymbol: Any, line: int, column: int, msg: str, e: Any) -> None:
        self.errors.append(f"Line {line}:{column} {msg}")


@dataclass
class GuardrailResult:
    """Result of validating a Cypher query against syntax, safety, and graph schema rules."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    error_code: str | None = None
    extracted_labels: list[str] = field(default_factory=list)
    extracted_rel_types: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


_PLACEHOLDER_PATTERNS = re.compile(
    r"(?:<your_[a-z0-9_]*>|<id>|<node_id>|<entity_id>|\byour_id_here\b|\binsert_id_here\b|\bplaceholder_id\b|path/to/)",
    re.IGNORECASE,
)

_FORBIDDEN_CALL_PREFIXES = (
    "dbms.",
    "db.create",
    "apoc.cypher.",
    "apoc.periodic.",
    "apoc.create.",
    "apoc.refactor.",
    "apoc.Nodes.delete",
    "apoc.schema.",
    "apoc.trigger.",
    "apoc.load.jdbcUpdate",
    "gds.graph.drop",
)

# Extra non-openCypher admin/DDL keywords checked only outside string literals/comments
_NON_READ_KEYWORDS = {
    "CREATE",
    "MERGE",
    "DELETE",
    "DETACH",
    "SET",
    "REMOVE",
    "DROP",
    "FOREACH",
}

_DRIVER_CACHE: dict[tuple[str, tuple[str, str] | None], Any] = {}


def _get_neo4j_driver(uri: str, auth: tuple[str, str] | None) -> Any:
    key = (uri, auth)
    if key not in _DRIVER_CACHE:
        from neo4j import GraphDatabase

        _DRIVER_CACHE[key] = GraphDatabase.driver(uri, auth=auth)
    return _DRIVER_CACHE[key]


class _SchemaASTInspector(CypherParserVisitor):
    """Single-pass clause-ordered AST visitor for safety, variable typing, direction, and property checks."""

    def __init__(
        self,
        schema: GraphSchema | None,
        *,
        allow_mutations: bool,
        max_varlen_hops: int | None,
    ) -> None:
        super().__init__()
        self.schema = schema if (schema and not schema.is_empty()) else None
        self.allow_mutations = allow_mutations
        self.max_varlen_hops = max_varlen_hops

        self.node_vars: dict[str, set[str]] = {}
        self.rel_vars: dict[str, set[str]] = {}
        self.projected_aliases: set[str] = set()

        self.extracted_labels: list[str] = []
        self.extracted_rel_types: list[str] = []
        self.errors: list[tuple[str, str]] = []  # (error_code, message)
        self._in_shortest_path: int = 0

    def _add_error(self, code: str, msg: str) -> None:
        if not any(existing_msg == msg for _, existing_msg in self.errors):
            self.errors.append((code, msg))

    def _record_label(self, lbl: str) -> None:
        if lbl and lbl not in self.extracted_labels:
            self.extracted_labels.append(lbl)

    def _record_rel(self, rt: str) -> None:
        if rt and rt not in self.extracted_rel_types:
            self.extracted_rel_types.append(rt)

    # ── Safety checks ──────────────────────────────────────────────────────────

    def visitUpdatingStatement(self, ctx: CypherParser.UpdatingStatementContext) -> Any:
        if not self.allow_mutations:
            self._add_error(
                "READ_ONLY_VIOLATION",
                f"Mutating Cypher clause is forbidden in read-only mode: {ctx.getText()[:80]}",
            )
        return self.visitChildren(ctx)

    def _check_call_name(self, proc_name: str) -> None:
        low = proc_name.strip().lower()
        if not self.allow_mutations and any(low.startswith(p.lower()) for p in _FORBIDDEN_CALL_PREFIXES):
            self._add_error(
                "READ_ONLY_VIOLATION",
                f"Procedure call '{proc_name}' is forbidden in read-only mode.",
            )

    def visitQueryCallSt(self, ctx: CypherParser.QueryCallStContext) -> Any:
        if ctx.invocationName():
            self._check_call_name(ctx.invocationName().getText())
        return self.visitChildren(ctx)

    def visitStandaloneCall(self, ctx: CypherParser.StandaloneCallContext) -> Any:
        if ctx.invocationName():
            self._check_call_name(ctx.invocationName().getText())
        return self.visitChildren(ctx)

    # ── Pattern & Direction checks ─────────────────────────────────────────────

    def _inspect_node_pattern(self, node_ctx: CypherParser.NodePatternContext) -> tuple[str | None, set[str]]:
        var_name = _unquote(node_ctx.symbol().getText()) if node_ctx.symbol() else None
        explicit_labels: set[str] = set()
        if node_ctx.nodeLabels():
            for n_ctx in node_ctx.nodeLabels().name():
                lbl = _unquote(n_ctx.getText())
                explicit_labels.add(lbl)
                self._record_label(lbl)
                if self.schema and lbl not in self.schema.nodes:
                    valid_lbls = ", ".join(sorted(self.schema.nodes.keys()))
                    self._add_error(
                        "UNKNOWN_LABEL",
                        f"UNKNOWN_LABEL: Node label ':{lbl}' does not exist in schema. Valid labels: [{valid_lbls}].",
                    )

        if var_name and explicit_labels:
            self.node_vars.setdefault(var_name, set()).update(explicit_labels)

        effective_labels = set(explicit_labels)
        if var_name and var_name in self.node_vars:
            effective_labels.update(self.node_vars[var_name])

        # Validate inline map properties on node pattern: (n:Person {name: 'Alice'})
        if node_ctx.properties() and node_ctx.properties().mapLit():
            for pair in node_ctx.properties().mapLit().mapPair():
                prop = _unquote(pair.name().getText())
                self._validate_node_property(prop, effective_labels, var_name or "<anonymous>")
                if pair.expression():
                    self.visit(pair.expression())

        return var_name, effective_labels

    def _validate_node_property(self, prop: str, labels: set[str], owner_desc: str) -> None:
        if not self.schema or not self.schema.all_properties:
            return
        valid_known_labels = {l for l in labels if l in self.schema.nodes}
        if valid_known_labels:
            allowed: set[str] = set()
            for l in valid_known_labels:
                allowed.update(self.schema.nodes.get(l, set()))
            # Only enforce per-label property whitelist if at least one of those labels declares properties
            # or if the property doesn't exist anywhere or belongs exclusively to other labels
            if prop not in allowed:
                lbl_str = ":".join(sorted(valid_known_labels))
                allowed_str = ", ".join(sorted(allowed)) if allowed else "(none)"
                self._add_error(
                    "UNKNOWN_PROPERTY",
                    f"UNKNOWN_PROPERTY: Property '{prop}' does not exist on (:{lbl_str}) for '{owner_desc}'. Allowed properties on (:{lbl_str}): [{allowed_str}].",
                )
        else:
            if prop not in self.schema.all_properties:
                self._add_error(
                    "UNKNOWN_PROPERTY",
                    f"UNKNOWN_PROPERTY: Property '{prop}' does not exist anywhere in the schema.",
                )

    def _validate_rel_property(self, prop: str, rel_types: set[str], owner_desc: str) -> None:
        if not self.schema:
            return
        known_rts = {r for r in rel_types if r in self.schema.all_rel_types}
        if known_rts:
            allowed: set[str] = set()
            for r in known_rts:
                allowed.update(self.schema.rel_props.get(r, set()))
            if prop not in allowed:
                rt_str = "|".join(sorted(known_rts))
                allowed_str = ", ".join(sorted(allowed)) if allowed else "(none)"
                self._add_error(
                    "UNKNOWN_PROPERTY",
                    f"UNKNOWN_PROPERTY: Relationship property '{prop}' does not exist on [:{rt_str}] ('{owner_desc}'). Allowed: [{allowed_str}].",
                )
        elif self.schema.all_properties and prop not in self.schema.all_properties:
            self._add_error(
                "UNKNOWN_PROPERTY",
                f"UNKNOWN_PROPERTY: Property '{prop}' does not exist in schema.",
            )

    def _inspect_chain(
        self,
        first_node: CypherParser.NodePatternContext,
        chains: list[CypherParser.PatternElemChainContext],
    ) -> None:
        left_var, left_labels = self._inspect_node_pattern(first_node)

        for step in chains:
            rel_pat = step.relationshipPattern()
            right_node = step.nodePattern()
            right_var, right_labels = self._inspect_node_pattern(right_node)

            detail = rel_pat.relationDetail() if rel_pat else None
            rel_var = _unquote(detail.symbol().getText()) if (detail and detail.symbol()) else None
            rel_types: list[str] = []

            if detail and detail.relationshipTypes():
                for n_ctx in detail.relationshipTypes().name():
                    rt = _unquote(n_ctx.getText())
                    rel_types.append(rt)
                    self._record_rel(rt)
                    if self.schema and rt not in self.schema.all_rel_types:
                        valid_rts = ", ".join(sorted(self.schema.all_rel_types))
                        self._add_error(
                            "UNKNOWN_REL_TYPE",
                            f"UNKNOWN_REL_TYPE: Relationship type '[:{rt}]' does not exist in schema. Valid types: [{valid_rts}].",
                        )

            if rel_var and rel_types:
                self.rel_vars.setdefault(rel_var, set()).update(rel_types)

            # Check variable-length hop bounds (* / *1.. / *1..50), permitting shortestPath((a)-[*]-(b))
            if detail and detail.rangeLit() and self.max_varlen_hops is not None and self._in_shortest_path == 0:
                rng_txt = detail.rangeLit().getText().replace(" ", "")
                # rng_txt looks like "*", "*2", "*1..", "*..5", "*1..4"
                body = rng_txt.lstrip("*")
                if body == "":
                    self._add_error(
                        "PLACEHOLDER_OR_DOS",
                        f"Unbounded variable-length path '[{rng_txt}]' is blocked; specify an upper hop bound <= {self.max_varlen_hops} (e.g. *1..4).",
                    )
                elif ".." in body:
                    _, upper_str = body.split("..", 1)
                    if not upper_str:
                        self._add_error(
                            "PLACEHOLDER_OR_DOS",
                            f"Open-ended variable-length path '[{rng_txt}]' is blocked; specify an upper hop bound <= {self.max_varlen_hops}.",
                        )
                    elif int(upper_str) > self.max_varlen_hops:
                        self._add_error(
                            "PLACEHOLDER_OR_DOS",
                            f"Variable-length path '[{rng_txt}]' exceeds max hop limit of {self.max_varlen_hops}.",
                        )
                elif body.isdigit() and int(body) > self.max_varlen_hops:
                    self._add_error(
                        "PLACEHOLDER_OR_DOS",
                        f"Fixed path length '[{rng_txt}]' exceeds max hop limit of {self.max_varlen_hops}.",
                    )

            # Check inline relationship map properties
            if detail and detail.properties() and detail.properties().mapLit():
                eff_rts = set(rel_types) | (self.rel_vars.get(rel_var, set()) if rel_var else set())
                for pair in detail.properties().mapLit().mapPair():
                    prop = _unquote(pair.name().getText())
                    self._validate_rel_property(prop, eff_rts, rel_var or "<rel>")
                    if pair.expression():
                        self.visit(pair.expression())

            # Check arrow direction against schema triplets!
            has_lt = rel_pat.LT() is not None
            has_gt = rel_pat.GT() is not None
            if self.schema and self.schema.triplets and rel_types:
                self._verify_and_infer_direction(
                    rel_types=rel_types,
                    has_lt=has_lt,
                    has_gt=has_gt,
                    left_var=left_var,
                    left_labels=left_labels,
                    right_var=right_var,
                    right_labels=right_labels,
                )
                # Refresh effective labels if inferred
                if left_var and left_var in self.node_vars:
                    left_labels = set(self.node_vars[left_var])
                if right_var and right_var in self.node_vars:
                    right_labels = set(self.node_vars[right_var])

            left_var, left_labels = right_var, right_labels

    def _verify_and_infer_direction(
        self,
        *,
        rel_types: list[str],
        has_lt: bool,
        has_gt: bool,
        left_var: str | None,
        left_labels: set[str],
        right_var: str | None,
        right_labels: set[str],
    ) -> None:
        assert self.schema is not None
        known_rts = [rt for rt in rel_types if rt in self.schema.all_rel_types]
        if not known_rts:
            return

        valid_pairs: set[tuple[str, str]] = set()
        for rt in known_rts:
            for s_lbl, r_type, e_lbl in self.schema.triplets:
                if r_type == rt:
                    valid_pairs.add((s_lbl, e_lbl))
        if not valid_pairs:
            return

        # Undirected pattern: (left)-[:REL]-(right) -> valid if either (l, r) or (r, l) exists
        if not has_lt and not has_gt:
            if left_labels and right_labels:
                ok = any(
                    (l, r) in valid_pairs or (r, l) in valid_pairs
                    for l in left_labels
                    for r in right_labels
                )
                if not ok:
                    hints = ", ".join(f"(:{s})-[:{known_rts[0]}]->(:{e})" for s, e in sorted(valid_pairs))
                    self._add_error(
                        "REVERSED_DIRECTION",
                        f"REVERSED_DIRECTION: Labels (:{'|'.join(sorted(left_labels))}) and (:{'|'.join(sorted(right_labels))}) cannot be connected by [:{'|'.join(known_rts)}]. Schema defines: {hints}.",
                    )
            return

        # Directed edge: determine semantic source -> target
        if has_gt and not has_lt:
            src_var, src_labels = left_var, left_labels
            dst_var, dst_labels = right_var, right_labels
            written_pat = f"(:{'|'.join(sorted(left_labels)) or '?'})-[:{'|'.join(known_rts)}]->(:{'|'.join(sorted(right_labels)) or '?'})"
        elif has_lt and not has_gt:
            src_var, src_labels = right_var, right_labels
            dst_var, dst_labels = left_var, left_labels
            written_pat = f"(:{'|'.join(sorted(left_labels)) or '?'})<-[:{'|'.join(known_rts)}]-(:{'|'.join(sorted(right_labels)) or '?'})"
        else:
            return

        allowed_srcs = {s for s, _ in valid_pairs}
        allowed_dsts = {e for _, e in valid_pairs}
        hints = ", ".join(f"(:{s})-[:{known_rts[0]}]->(:{e})" for s, e in sorted(valid_pairs))

        if src_labels and dst_labels:
            if not any((s, d) in valid_pairs for s in src_labels for d in dst_labels):
                self._add_error(
                    "REVERSED_DIRECTION",
                    f"REVERSED_DIRECTION: Pattern {written_pat} violates schema direction/endpoints. Valid schema direction: {hints}.",
                )
                return
        elif src_labels and not dst_labels:
            if not (src_labels & allowed_srcs):
                self._add_error(
                    "REVERSED_DIRECTION",
                    f"REVERSED_DIRECTION: Pattern {written_pat} starts from invalid source label; valid schema direction: {hints}.",
                )
                return
            # Infer unambiguous target label for downstream property verification
            matching_dsts = {e for s, e in valid_pairs if s in src_labels}
            if dst_var and len(matching_dsts) == 1:
                self.node_vars.setdefault(dst_var, set()).update(matching_dsts)
        elif dst_labels and not src_labels:
            if not (dst_labels & allowed_dsts):
                self._add_error(
                    "REVERSED_DIRECTION",
                    f"REVERSED_DIRECTION: Pattern {written_pat} points to invalid target label; valid schema direction: {hints}.",
                )
                return
            matching_srcs = {s for s, e in valid_pairs if e in dst_labels}
            if src_var and len(matching_srcs) == 1:
                self.node_vars.setdefault(src_var, set()).update(matching_srcs)
        else:
            # Neither side explicitly labeled yet: infer if relationship has unique source/target
            if src_var and len(allowed_srcs) == 1:
                self.node_vars.setdefault(src_var, set()).update(allowed_srcs)
            if dst_var and len(allowed_dsts) == 1:
                self.node_vars.setdefault(dst_var, set()).update(allowed_dsts)

    def visitPatternElem(self, ctx: CypherParser.PatternElemContext) -> Any:
        raw_head = ctx.getText()[:20].lower()
        is_sp = raw_head.startswith(("shortestpath(", "allshortestpaths("))
        if is_sp:
            self._in_shortest_path += 1
        try:
            if ctx.patternElem():
                return self.visit(ctx.patternElem())
            if ctx.nodePattern():
                self._inspect_chain(ctx.nodePattern(), list(ctx.patternElemChain() or []))
                return None
            return self.visitChildren(ctx)
        finally:
            if is_sp:
                self._in_shortest_path -= 1

    def visitRelationshipsChainPattern(self, ctx: CypherParser.RelationshipsChainPatternContext) -> Any:
        if ctx.nodePattern():
            self._inspect_chain(ctx.nodePattern(), list(ctx.patternElemChain() or []))
            return None
        return self.visitChildren(ctx)

    # ── WITH alias propagation & Property expressions ──────────────────────────

    def visitWithSt(self, ctx: CypherParser.WithStContext) -> Any:
        # First visit expressions inside WITH (using current scope bindings)
        proj_body = ctx.projectionBody()
        if proj_body and proj_body.projectionItems():
            new_node_bindings: dict[str, set[str]] = {}
            new_rel_bindings: dict[str, set[str]] = {}
            for item in proj_body.projectionItems().projectionItem():
                if item.expression():
                    self.visit(item.expression())
                if item.AS() and item.symbol():
                    alias = _unquote(item.symbol().getText())
                    self.projected_aliases.add(alias)
                    raw_expr = item.expression().getText().strip() if item.expression() else ""
                    unq_expr = _unquote(raw_expr)
                    if unq_expr in self.node_vars:
                        new_node_bindings[alias] = set(self.node_vars[unq_expr])
                    elif unq_expr in self.rel_vars:
                        new_rel_bindings[alias] = set(self.rel_vars[unq_expr])
            self.node_vars.update(new_node_bindings)
            self.rel_vars.update(new_rel_bindings)

            # Visit ORDER BY / SKIP / LIMIT inside projectionBody AFTER registering aliases!
            if proj_body.orderSt():
                self.visit(proj_body.orderSt())
            if proj_body.skipSt():
                self.visit(proj_body.skipSt())
            if proj_body.limitSt():
                self.visit(proj_body.limitSt())

        if ctx.where():
            self.visit(ctx.where())
        return None

    def visitReturnSt(self, ctx: CypherParser.ReturnStContext) -> Any:
        proj_body = ctx.projectionBody()
        if proj_body and proj_body.projectionItems():
            for item in proj_body.projectionItems().projectionItem():
                if item.expression():
                    self.visit(item.expression())
                if item.AS() and item.symbol():
                    self.projected_aliases.add(_unquote(item.symbol().getText()))
            if proj_body.orderSt():
                self.visit(proj_body.orderSt())
            if proj_body.skipSt():
                self.visit(proj_body.skipSt())
            if proj_body.limitSt():
                self.visit(proj_body.limitSt())
        return None

    def visitPropertyOrLabelExpression(self, ctx: CypherParser.PropertyOrLabelExpressionContext) -> Any:
        # Handles `WHERE n:Admin` label checks in expressions
        if ctx.nodeLabels():
            for n_ctx in ctx.nodeLabels().name():
                lbl = _unquote(n_ctx.getText())
                self._record_label(lbl)
                if self.schema and lbl not in self.schema.nodes:
                    valid_lbls = ", ".join(sorted(self.schema.nodes.keys()))
                    self._add_error(
                        "UNKNOWN_LABEL",
                        f"UNKNOWN_LABEL: Node label ':{lbl}' does not exist in schema. Valid labels: [{valid_lbls}].",
                    )
        return self.visitChildren(ctx)

    def visitPropertyExpression(self, ctx: CypherParser.PropertyExpressionContext) -> Any:
        names = list(ctx.name() or [])
        atom = ctx.atom()
        if names and atom and atom.symbol():
            raw_sym = atom.symbol().getText().strip()
            # Ignore numeric float literals parsed by antlr4-cypher as symbol(digits).name(digits)
            if raw_sym and not raw_sym.startswith("`") and raw_sym[0].isdigit():
                return self.visitChildren(ctx)
            base_var = _unquote(raw_sym)
            prop = _unquote(names[0].getText())
            if base_var in self.node_vars:
                self._validate_node_property(prop, self.node_vars[base_var], base_var)
            elif base_var in self.rel_vars:
                self._validate_rel_property(prop, self.rel_vars[base_var], base_var)
            elif base_var not in self.projected_aliases:
                # Untyped graph variable (e.g. MATCH (n) RETURN n.prop)
                self._validate_node_property(prop, set(), base_var)
        return self.visitChildren(ctx)


def _scan_tokens_for_safety_and_placeholders(
    tokens: list[Token],
    *,
    allow_mutations: bool,
) -> tuple[str | None, str | None]:
    """Inspect lexer tokens while ignoring string literals and comments."""
    symbolic = CypherLexer.symbolicNames
    non_ws_texts: list[tuple[str, str]] = []  # (sym_name, text)

    for tok in tokens:
        if tok.type == Token.EOF or tok.channel != Token.DEFAULT_CHANNEL:
            continue
        sym_name = symbolic[tok.type] if 0 <= tok.type < len(symbolic) else ""
        txt = tok.text or ""
        if sym_name == "SP" or not txt.strip():
            continue
        if sym_name in ("STRING_LITERAL1", "STRING_LITERAL2") or (
            (txt.startswith("'") and txt.endswith("'")) or (txt.startswith('"') and txt.endswith('"'))
        ):
            if _PLACEHOLDER_PATTERNS.search(txt):
                return (
                    "PLACEHOLDER_OR_DOS",
                    f"Invented placeholder value {txt} is not allowed; refuse with missing_info when target IDs are absent.",
                )
            continue
        non_ws_texts.append((sym_name, txt.upper()))

    if not allow_mutations:
        for i, (sym_name, upper_txt) in enumerate(non_ws_texts):
            # Ignore property accesses (`.set`), labels (`:SET`), and map-literal keys (`{set: 1, create: 2}`)
            prev_txt = non_ws_texts[i - 1][1] if i > 0 else ""
            next_txt = non_ws_texts[i + 1][1] if i + 1 < len(non_ws_texts) else ""
            if prev_txt in (".", ":"):
                continue
            if prev_txt in ("{", ",") and next_txt == ":":
                continue
            if upper_txt in _NON_READ_KEYWORDS:
                return (
                    "READ_ONLY_VIOLATION",
                    f"Keyword '{upper_txt}' is forbidden in read-only mode.",
                )
            if upper_txt == "LOAD" and i + 1 < len(non_ws_texts) and non_ws_texts[i + 1][1] == "CSV":
                return (
                    "READ_ONLY_VIOLATION",
                    "LOAD CSV is forbidden in read-only mode.",
                )

    return None, None


def validate_cypher(
    cypher: str,
    schema: GraphSchema | str | None = None,
    *,
    allow_mutations: bool = False,
    max_varlen_hops: int | None = 10,
    neo4j_uri: str | None = None,
    neo4j_auth: tuple[str, str] | None = None,
) -> GuardrailResult:
    """Validate Cypher syntax, read-only safety, directional schema triplets, and optional Neo4j EXPLAIN."""
    t0 = time.perf_counter()

    if not cypher or not cypher.strip():
        return GuardrailResult(
            valid=False,
            errors=["EMPTY_CYPHER: Cypher query is empty."],
            error_code="EMPTY_CYPHER",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    parsed_schema: GraphSchema | None
    if isinstance(schema, str):
        parsed_schema = parse_graph_schema(schema)
    else:
        parsed_schema = schema

    query_str = unescape_cypher_whitespace(cypher).strip()

    # 1. Lexer & Parser with silent custom error listener
    err_listener = _SilentSyntaxErrorListener()
    lexer = CypherLexer(InputStream(query_str))
    lexer.removeErrorListeners()
    lexer.addErrorListener(err_listener)

    token_stream = CommonTokenStream(lexer)
    token_stream.fill()

    # Pre-check read-only & placeholder rules on non-string tokens BEFORE syntax error return
    # so DDL commands like `DROP INDEX ...` not in openCypher read grammar still report READ_ONLY_VIOLATION!
    tok_code, tok_err = _scan_tokens_for_safety_and_placeholders(
        token_stream.tokens,
        allow_mutations=allow_mutations,
    )
    if tok_code and tok_err:
        return GuardrailResult(
            valid=False,
            errors=[tok_err],
            error_code=tok_code,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    parser = CypherParser(token_stream)
    parser.removeErrorListeners()
    parser.addErrorListener(err_listener)
    tree = parser.script()

    if err_listener.errors:
        return GuardrailResult(
            valid=False,
            errors=[f"SYNTAX_ERROR: {e}" for e in err_listener.errors[:3]],
            error_code="SYNTAX_ERROR",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 2. AST Safety + Schema Whitelist + Directional Triplet Verification
    inspector = _SchemaASTInspector(
        parsed_schema,
        allow_mutations=allow_mutations,
        max_varlen_hops=max_varlen_hops,
    )
    inspector.visit(tree)

    if inspector.errors:
        primary_code = inspector.errors[0][0]
        return GuardrailResult(
            valid=False,
            errors=[msg for _, msg in inspector.errors],
            error_code=primary_code,
            extracted_labels=inspector.extracted_labels,
            extracted_rel_types=inspector.extracted_rel_types,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 3. Optional Tier-2 Live Neo4j `EXPLAIN` Verification
    if neo4j_uri:
        try:
            driver = _get_neo4j_driver(neo4j_uri, neo4j_auth)
            explain_q = query_str if query_str.upper().startswith("EXPLAIN ") else f"EXPLAIN {query_str}"
            with driver.session() as session:
                res = session.run(explain_q)
                res.consume()
        except Exception as exc:
            return GuardrailResult(
                valid=False,
                errors=[f"NEO4J_EXPLAIN_ERROR: {exc}"],
                error_code="NEO4J_EXPLAIN_ERROR",
                extracted_labels=inspector.extracted_labels,
                extracted_rel_types=inspector.extracted_rel_types,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    return GuardrailResult(
        valid=True,
        errors=[],
        error_code=None,
        extracted_labels=inspector.extracted_labels,
        extracted_rel_types=inspector.extracted_rel_types,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )
