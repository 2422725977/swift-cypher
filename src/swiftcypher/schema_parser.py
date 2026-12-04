"""Multi-format GraphRAG schema parser and format converters (Neo4j Markdown, Property-Map, Arrow DDL)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


def _clean_ident(raw: str) -> str:
    """Strip surrounding quotes, backticks, colons, and whitespace from a schema identifier."""
    s = raw.strip()
    if s.startswith(":"):
        s = s[1:].strip()
    if (s.startswith("`") and s.endswith("`")) or (s.startswith("'") and s.endswith("'")) or (
        s.startswith('"') and s.endswith('"')
    ):
        s = s[1:-1].strip()
    return s


@dataclass
class GraphSchema:
    """Normalized graph schema representation."""

    nodes: dict[str, set[str]] = field(default_factory=dict)
    rel_props: dict[str, set[str]] = field(default_factory=dict)
    triplets: set[tuple[str, str, str]] = field(default_factory=set)

    @property
    def all_rel_types(self) -> set[str]:
        return {r for _, r, _ in self.triplets} | set(self.rel_props.keys())

    @property
    def all_properties(self) -> set[str]:
        props: set[str] = set()
        for pset in self.nodes.values():
            props.update(pset)
        for pset in self.rel_props.values():
            props.update(pset)
        return props

    def is_empty(self) -> bool:
        return not self.nodes and not self.triplets


_MD_HEADER_LABEL_RE = re.compile(r"^\s*-\s*\*\*(.+?)\*\*\s*$")
_MD_PROP_BULLET_RE = re.compile(r"^\s*-\s*`?([A-Za-z_][A-Za-z0-9_]*|`[^`]+`)`?\s*:")
_PROP_MAP_LINE_RE = re.compile(
    r"^\s*(?:-\s*)?(`[^`]+`|[A-Za-z_][A-Za-z0-9_ ]*?)\s*\{([^}]*)\}\s*,?\s*$"
)
_DICT_TRIPLET_RE = re.compile(
    r"\{\s*['\"]start['\"]\s*:\s*['\"`]?([^,'\"`}]+?)['\"`]?\s*,\s*"
    r"['\"]type['\"]\s*:\s*['\"`]?([^,'\"`}]+?)['\"`]?\s*,\s*"
    r"['\"]end['\"]\s*:\s*['\"`]?([^,'\"`}]+?)['\"`]?\s*\}",
    re.IGNORECASE,
)
# Matches (:A {p: T})-[:R {q: T}]->(:B {k: T}) OR (:B)<-[:R]-(:A)
_ARROW_FWD_RE = re.compile(
    r"\(\s*[A-Za-z0-9_]*\s*:\s*(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s*(?:\{([^}]*)\})?\s*\)"
    r"\s*-\s*\[\s*[A-Za-z0-9_]*\s*:\s*(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s*(?:\{([^}]*)\})?\s*\]\s*->\s*"
    r"\(\s*[A-Za-z0-9_]*\s*:\s*(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s*(?:\{([^}]*)\})?\s*\)"
)
_ARROW_REV_RE = re.compile(
    r"\(\s*[A-Za-z0-9_]*\s*:\s*(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s*(?:\{([^}]*)\})?\s*\)"
    r"\s*<-\s*\[\s*[A-Za-z0-9_]*\s*:\s*(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s*(?:\{([^}]*)\})?\s*\]\s*-\s*"
    r"\(\s*[A-Za-z0-9_]*\s*:\s*(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s*(?:\{([^}]*)\})?\s*\)"
)
_STANDALONE_NODE_DDL_RE = re.compile(
    r"\(\s*[A-Za-z0-9_]*\s*:\s*(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s*(?:\{([^}]*)\})?\s*\)"
)


def _extract_brace_props(brace_body: str | None) -> set[str]:
    if not brace_body or not brace_body.strip():
        return set()
    props: set[str] = set()
    for part in brace_body.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            key = part.split(":", 1)[0].strip()
        else:
            key = part.split()[0].strip()
        cleaned = _clean_ident(key)
        if cleaned:
            props.add(cleaned)
    return props


def parse_graph_schema(schema_text: str) -> GraphSchema:
    """Parse Neo4j Markdown, APOC JSON, Property-Map/Dict, or Compact Arrow DDL schema text into GraphSchema."""
    gs = GraphSchema()
    if not schema_text or not schema_text.strip():
        return gs

    stripped = schema_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            apoc_obj = json.loads(stripped)
            if isinstance(apoc_obj, dict) and any(
                isinstance(v, dict) and ("properties" in v or "type" in v) for v in apoc_obj.values()
            ):
                for key, entry in apoc_obj.items():
                    if not isinstance(entry, dict):
                        continue
                    etype = str(entry.get("type", "")).lower()
                    props_dict = entry.get("properties")
                    prop_names = set(props_dict.keys()) if isinstance(props_dict, dict) else set()
                    if etype == "relationship":
                        gs.rel_props.setdefault(key, set()).update(prop_names)
                    else:
                        gs.nodes.setdefault(key, set()).update(prop_names)
                        rels_dict = entry.get("relationships")
                        if isinstance(rels_dict, dict):
                            for r_type, r_info in rels_dict.items():
                                if not isinstance(r_info, dict):
                                    continue
                                r_p = r_info.get("properties")
                                if isinstance(r_p, dict) and r_p:
                                    gs.rel_props.setdefault(r_type, set()).update(r_p.keys())
                                direction = str(r_info.get("direction", "out")).lower()
                                for tgt_lbl in r_info.get("labels", []) or []:
                                    gs.nodes.setdefault(str(tgt_lbl), set())
                                    if direction == "in":
                                        gs.triplets.add((str(tgt_lbl), r_type, key))
                                    else:
                                        gs.triplets.add((key, r_type, str(tgt_lbl)))
                return gs
        except Exception:
            pass

    # 1. Extract all forward & reverse arrow triplets across the entire text (handles chained arrows too)
    # To support chained (:A)-[:R1]->(:B)-[:R2]->(:C), scan iteratively with overlapping start
    pos = 0
    while True:
        m = _ARROW_FWD_RE.search(schema_text, pos)
        if not m:
            break
        start_lbl = _clean_ident(m.group(1))
        start_props = _extract_brace_props(m.group(2))
        rel_type = _clean_ident(m.group(3))
        r_props = _extract_brace_props(m.group(4))
        end_lbl = _clean_ident(m.group(5))
        end_props = _extract_brace_props(m.group(6))

        gs.nodes.setdefault(start_lbl, set()).update(start_props)
        gs.nodes.setdefault(end_lbl, set()).update(end_props)
        if r_props:
            gs.rel_props.setdefault(rel_type, set()).update(r_props)
        gs.triplets.add((start_lbl, rel_type, end_lbl))
        # Advance to start of the right-hand node so chains (:A)-[:R1]->(:B)-[:R2]->(:C) also match (:B)-[:R2]->(:C)
        right_paren = schema_text.rfind("(", m.start(), m.end())
        pos = right_paren if right_paren > m.start() else m.end()

    pos = 0
    while True:
        m = _ARROW_REV_RE.search(schema_text, pos)
        if not m:
            break
        end_lbl = _clean_ident(m.group(1))
        end_props = _extract_brace_props(m.group(2))
        rel_type = _clean_ident(m.group(3))
        r_props = _extract_brace_props(m.group(4))
        start_lbl = _clean_ident(m.group(5))
        start_props = _extract_brace_props(m.group(6))

        gs.nodes.setdefault(start_lbl, set()).update(start_props)
        gs.nodes.setdefault(end_lbl, set()).update(end_props)
        if r_props:
            gs.rel_props.setdefault(rel_type, set()).update(r_props)
        gs.triplets.add((start_lbl, rel_type, end_lbl))
        right_paren = schema_text.rfind("(", m.start(), m.end())
        pos = right_paren if right_paren > m.start() else m.end()

    # 2. Extract dict-formatted triplets {'start': A, 'type': R, 'end': B}
    for m in _DICT_TRIPLET_RE.finditer(schema_text):
        s_lbl, r_type, e_lbl = _clean_ident(m.group(1)), _clean_ident(m.group(2)), _clean_ident(m.group(3))
        if s_lbl and r_type and e_lbl:
            gs.nodes.setdefault(s_lbl, set())
            gs.nodes.setdefault(e_lbl, set())
            gs.triplets.add((s_lbl, r_type, e_lbl))

    # 3. Line-by-line section state machine for Markdown & Property-Map formats
    section: str = "nodes"  # "nodes" | "rel_props" | "rels"
    current_owner: str | None = None

    for raw_line in schema_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()

        if lower.startswith("node properties") or "node labels and their properties" in lower or lower.startswith("nodes:"):
            section = "nodes"
            current_owner = None
            continue
        if lower.startswith("relationship properties"):
            section = "rel_props"
            current_owner = None
            continue
        if lower.startswith("the relationships") or lower.startswith("relevant relationships") or lower.startswith("relationships:"):
            section = "rels"
            current_owner = None
            continue

        # Markdown bold owner header: - **Label**
        m_hdr = _MD_HEADER_LABEL_RE.match(raw_line)
        if m_hdr:
            current_owner = _clean_ident(m_hdr.group(1))
            if section == "nodes":
                gs.nodes.setdefault(current_owner, set())
            elif section == "rel_props":
                gs.rel_props.setdefault(current_owner, set())
            continue

        # Markdown indented property bullet: - `prop`: STRING ...
        if current_owner and section in ("nodes", "rel_props"):
            m_prop = _MD_PROP_BULLET_RE.match(raw_line)
            if m_prop:
                pname = _clean_ident(m_prop.group(1))
                if section == "nodes":
                    gs.nodes.setdefault(current_owner, set()).add(pname)
                else:
                    gs.rel_props.setdefault(current_owner, set()).add(pname)
                continue

        # Inline comma-separated or single-line Label {prop: TYPE, ...}
        if section in ("nodes", "rel_props") and "{" in line and "}" in line and not line.startswith("{") and "->" not in line and "<-" not in line:
            # Handle multiple `Movie {title: STRING}, Person {name: STRING}` on one line
            for m_inline in re.finditer(r"(`[^`]+`|[A-Za-z_][A-Za-z0-9_ ]*?)\s*\{([^}]*)\}", line):
                ident = _clean_ident(m_inline.group(1))
                if not ident or ident.lower() in ("node", "nodes", "properties", "graph", "schema"):
                    continue
                props = _extract_brace_props(m_inline.group(2))
                if section == "nodes":
                    gs.nodes.setdefault(ident, set()).update(props)
                else:
                    gs.rel_props.setdefault(ident, set()).update(props)
            continue

    # 4. Catch standalone (:Person {name: STRING}) DDL definitions when no relationships exist
    for m_node in _STANDALONE_NODE_DDL_RE.finditer(schema_text):
        lbl = _clean_ident(m_node.group(1))
        props = _extract_brace_props(m_node.group(2))
        if lbl:
            gs.nodes.setdefault(lbl, set()).update(props)

    return gs


def _fmt_ident(name: str) -> str:
    return f"`{name}`" if " " in name else name


def render_compact_ddl(schema: GraphSchema) -> str:
    """Render GraphSchema into compact arrow DDL format."""
    lines: list[str] = []
    covered_nodes: set[str] = set()

    # Emit node declarations with properties first so all properties survive round-trip cleanly
    for lbl in sorted(schema.nodes):
        props = sorted(schema.nodes[lbl])
        prop_str = ", ".join(f"{_fmt_ident(p)}: ANY" for p in props)
        if prop_str:
            lines.append(f"(:{_fmt_ident(lbl)} {{{prop_str}}})")
        else:
            lines.append(f"(:{_fmt_ident(lbl)})")
        covered_nodes.add(lbl)

    for s_lbl, r_type, e_lbl in sorted(schema.triplets):
        r_props = sorted(schema.rel_props.get(r_type, set()))
        r_prop_str = f" {{{', '.join(f'{_fmt_ident(p)}: ANY' for p in r_props)}}}" if r_props else ""
        lines.append(f"(:{_fmt_ident(s_lbl)})-[:{_fmt_ident(r_type)}{r_prop_str}]->(:{_fmt_ident(e_lbl)})")

    return "\n".join(lines)


def render_property_map(schema: GraphSchema) -> str:
    """Render GraphSchema into property-map + dict relationship format."""
    lines = ["Graph schema: Relevant node labels and their properties (with datatypes) are:"]
    for lbl in sorted(schema.nodes):
        props = sorted(schema.nodes[lbl])
        prop_str = ", ".join(f"{p}: STRING" for p in props)
        lines.append(f"{lbl} {{{prop_str}}}")
    if schema.rel_props:
        lines.append("Relationship properties:")
        for r_type in sorted(schema.rel_props):
            props = sorted(schema.rel_props[r_type])
            if props:
                prop_str = ", ".join(f"{p}: STRING" for p in props)
                lines.append(f"{r_type} {{{prop_str}}}")
    lines.append("Relevant relationships are:")
    for s_lbl, r_type, e_lbl in sorted(schema.triplets):
        lines.append(f"{{'start': '{s_lbl}', 'type': '{r_type}', 'end': '{e_lbl}'}}")
    return "\n".join(lines)
