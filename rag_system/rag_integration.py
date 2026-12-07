"""Bridge neural-network predictions to the RAG knowledge base.

Profiled classes use a build-time lookup (no runtime LLM/vector query); unprofiled
classes fall back to a dense query over all collections. Blacklisted classes
(default: Benign) never trigger RAG.
"""

import json
import re
from pathlib import Path

from text_utils import norm_key

PROFILES_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "knowledge" / "class_profiles.json"

# How much of a reference entry's raw source text to show on the console.
MAX_SOURCE_CHARS = 360

_MD_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")              # [text](url)
_STIX_LINK = re.compile(r"\[(https?://[^\s\]]+)\s+([^\]]+)\]")  # STIX's [url text]


def clean_stix_text(text: str) -> str:
    """Strip wrappers, link markup and citations from reference text; keep NVD details
    (weakness, severity, affected products, KEV flag) as part of the explanation."""
    if not text:
        return ""
    t = text.strip()
    t = re.sub(r"^(?:Technique|Vulnerability|Mitigation):\s*[^.]*\.\s*Description:\s*", "", t)
    t = re.sub(r"\.\s*(?:Tactics|Mitigates):.*$", "", t, flags=re.S)
    t = _MD_LINK.sub(r"\1", t)
    t = _STIX_LINK.sub(r"\2", t)
    t = re.sub(r"\s*\(Citation: [^)]*\)", "", t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\.{2,}", ".", t)
    t = re.sub(r"\.\s\.", ". ", t)
    t = re.sub(r"\s([,;:])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    t = re.sub(r"\s*\.\s*$", ".", t)
    return t.strip()


def truncate_text(text: str, limit: int = MAX_SOURCE_CHARS) -> str:
    """Cut text at a word boundary for console display; note when truncated."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut:
        cut = cut[:cut.rfind(" ")]
    return cut.rstrip(" ,;:.") + " …"


def load_profiles(path=PROFILES_PATH):
    """Load the class_profiles.json 'classes' section, or {} if absent."""
    try:
        data = json.loads(Path(path).read_text())
        return data.get("classes", {})
    except (OSError, json.JSONDecodeError):
        return {}


#: Predicted names stored under a different profile key.
#: Reserved as a seam for classes whose profile key differs from the
#: model-emitted name; the deployed 13-class taxonomy needs no aliases.
#: KG twin: kg.store.CLASS_ALIASES.
DEFAULT_CLASS_ALIASES: dict = {}


class RAGIntegrator:
    def __init__(self, embedding_generator, blacklist_classes=None, profiles=None,
                 collection_names=None, alias_map=None):
        """Args: embedding_generator (with vector store), blacklist_classes (labels that
        skip RAG), profiles ({norm_key: profile}; defaults to class_profiles.json),
        collection_names (fallback query targets), alias_map (predicted_name -> profile_name).
        """
        self.generator = embedding_generator
        self.blacklist_classes = [c.lower() for c in (blacklist_classes or ["Benign"])]
        if profiles is None:
            profiles = load_profiles()
        self.profiles = {norm_key(k): v for k, v in profiles.items()}
        # Index every profile label so the profile resolves under any of its names;
        # aliases then cover names that appear in no profile's labels.
        for prof in self.profiles.values():
            for alias in prof.get("labels") or []:
                self.profiles.setdefault(norm_key(alias), prof)
        for src, dst in (alias_map if alias_map is not None
                         else DEFAULT_CLASS_ALIASES).items():
            target = self.profiles.get(norm_key(dst))
            if target is not None:
                self.profiles.setdefault(norm_key(src), target)
        self.collection_names = collection_names or [
            "stix_knowledge_base", "nvd_knowledge_base", "mitigation_knowledge_base",
        ]
        self.query_templates = [
            "What are the common techniques, TTPs, and descriptions related to {class_name}?",
            "Provide technical details for the attack category: {class_name}",
            "Identify relevant adversary tactics and patterns for {class_name}"
        ]

    def generate_query(self, predicted_class: str) -> str:
        """Build a semantic query from the predicted class name."""
        return self.query_templates[0].format(class_name=predicted_class)

    @staticmethod
    def _reference_header(verified: list) -> str:
        """Section header named for the mix of reference sources present."""
        kinds = {v.get("source_type") or "STIX_DATA" for v in verified}
        if kinds <= {"STIX_DATA"}:
            what = "ATT&CK techniques"
        elif kinds <= {"NVD"}:
            what = "NVD vulnerabilities"
        else:
            what = "ATT&CK techniques & NVD vulnerabilities"
        return f"Related {what} ({len(verified)}):"

    def _format_technique(self, v: dict, idx: int) -> list:
        """Render one verified reference entry: name, provenance, and its description."""
        meta = []
        if v.get("tactics"):
            meta.append(v["tactics"])
        if v.get("source_type"):
            meta.append(v["source_type"])
        suffix = f"  [{'; '.join(meta)}]" if meta else ""
        lines = [f"  {idx}. {v['name']}{suffix}"]
        desc = clean_stix_text(v.get("document", ""))
        if desc:
            lines.append(f"      {truncate_text(desc)}")
        return lines

    @staticmethod
    def _definition_heading(class_name: str, definition: str, default: str = "") -> str:
        """Format ``<Name> is: <definition>``, unless the definition already begins
        with the class name (then use it verbatim to avoid duplication)."""
        d = (definition or "").strip() or default
        if d.lower().startswith(class_name.lower()):
            return d
        return f"{class_name} is: {d}".rstrip()

    def _format_profile(self, profile: dict, class_name: str) -> str:
        """Render a verified class profile as human-readable context."""
        parts = [self._definition_heading(class_name, profile.get("definition", "")), ""]
        verified = profile.get("verified", [])
        parts.append(self._reference_header(verified))
        for i, v in enumerate(verified, 1):
            parts.append("")
            parts.extend(self._format_technique(v, i))
        # Mitigations are additive advice with the same shape as references.
        mitigations = profile.get("mitigations") or []
        if mitigations:
            parts.append("")
            parts.append(f"Mitigations ({len(mitigations)}):")
            for i, m in enumerate(mitigations, 1):
                parts.append("")
                parts.extend(self._format_technique(m, i))
        return "\n".join(parts)

    def _format_abstain(self, profile: dict, class_name: str) -> str:
        """Honest output when no technique survived verification."""
        parts = [
            self._definition_heading(class_name, profile.get("definition", ""),
                                    "unknown attack class"),
            "",
            "The class was detected, but no technique in the knowledge base could be verified as a match for it.",
        ]
        candidates = profile.get("candidates") or []
        if candidates:
            closest = ", ".join(
                f"{c['name']} (dist {c['distance']:.2f})" for c in candidates[:3]
            )
            parts.append(f"Closest unverified candidates: {closest}.")
        error = profile.get("error")
        if error:
            parts.append(f"Build-time note: {error}")
        return "\n".join(parts)

    def enrich_prediction(self, predicted_class: str, confidence: float):
        """Return the prediction plus mapping_status and enriched_context.

        Status is "profiled", "abstained", "fallback", or None when RAG is skipped
        (reported in skip_reason).
        """
        result = {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "rag_triggered": False,
            "mapping_status": None,
            "skip_reason": None,
            "enriched_context": None
        }

        if predicted_class.lower() in self.blacklist_classes:
            result["skip_reason"] = "blacklisted class"
            return result

        # Preferred path: cached build-time profile (no store access needed).
        profile = self.profiles.get(norm_key(predicted_class))
        if profile is not None:
            result["rag_triggered"] = True
            if profile.get("verified"):
                result["mapping_status"] = "profiled"
                result["enriched_context"] = self._format_profile(profile, predicted_class)
            else:
                result["mapping_status"] = "abstained"
                result["enriched_context"] = self._format_abstain(profile, predicted_class)
            return result

        # Fallback: query every collection and merge hits, since a novel class may
        # be documented in NVD but not ATT&CK (or vice versa).
        result["rag_triggered"] = True
        result["mapping_status"] = "fallback"
        query = self.generate_query(predicted_class)
        print(f"[RAG] Fallback (no profile) - querying: '{query}'")

        hits = []
        for coll in self.collection_names:
            res = self.generator.query_collection(query, n_results=3, collection_name=coll)
            if not res or "documents" not in res or not res.get("metadatas"):
                continue
            for j in range(len(res["documents"][0])):
                hits.append((res["documents"][0][j], res["metadatas"][0][j]))

        seen, merged = set(), []
        for doc, meta in hits:
            if not doc:
                continue
            key = (meta.get("name"), meta.get("source_type"))
            if key in seen:
                continue
            seen.add(key)
            merged.append((doc, meta))
        merged = merged[:5]

        context_parts = []
        for i, (doc, meta) in enumerate(merged, 1):
            name = meta.get('name', 'Unknown')
            source = f"  [{meta['source_type']}]" if meta.get("source_type") else ""
            parts = [f"  {i}. {name}{source}"]
            desc = clean_stix_text(doc)
            if desc:
                parts.append(f"      source: {truncate_text(desc)}")
            context_parts.append("\n".join(parts))

        if context_parts:
            header = "No build-time profile for this class; closest matches from the vector store:"
            result["enriched_context"] = header + "\n" + "\n".join(context_parts)
        else:
            result["enriched_context"] = "No relevant context found in the knowledge base."

        return result

    def enrich_with_graph(self, predicted_class: str, graph):
        """Add graph-only sections (tactics, shared classes, KEV/CWE, mitigations) to a prediction.

        ``graph`` is a ``kg.store.GraphIntegrator`` or None. Existing RAG output is
        untouched; a class absent from the graph yields kg_enabled=False and
        enriched_context=None so the caller can skip silently.
        """
        if graph is None:
            return {"kg_enabled": False, "enriched_context": None, "kg_status": "disabled"}
        if predicted_class.lower() in self.blacklist_classes:
            return {"kg_enabled": False, "enriched_context": None, "kg_status": "blacklisted class"}
        try:
            brief = graph.class_brief(predicted_class)
        except Exception:
            return {"kg_enabled": False, "enriched_context": None,
                    "kg_status": "KG query error"}
        if not brief or not brief.get("found"):
            return {"kg_enabled": False, "enriched_context": None,
                    "kg_status": "no KG profile for this class"}

        parts = [f"Knowledge graph ({brief.get('dataset', '')} class {brief.get('label', predicted_class)!r}):", ""]
        if brief["tactics"]:
            parts.append("  ATT&CK tactics implicated:")
            for t in brief["tactics"][:5]:
                techs = t.get("techniques_sample") or []
                sample = f" (via {', '.join(techs[:2])})" if techs else ""
                parts.append(f"    - {t['tactic']} — {t['techniques']} technique(s){sample}")
        if brief["shared_classes"]:
            parts.append("  Other classes sharing an underlying technique:")
            for c in brief["shared_classes"][:5]:
                parts.append(f"    - {c['other_label']} ({c['other_dataset']}) via {c['shared_technique']}")
        if brief["kev"]:
            parts.append("  CISA known-exploited vulnerabilities tied to it:")
            for k in brief["kev"][:5]:
                cwes = ", ".join(k.get("cwes") or [])
                weak = f" · weak spot {cwes}" if cwes else ""
                parts.append(f"    - {k['cve']} ({k['kev_name'] or 'KEV'}{weak})")
        if brief.get("weaknesses"):
            parts.append("  Weakness hotspots (CWE nodes behind its CVEs):")
            for w in brief["weaknesses"][:4]:
                parts.append(f"    - {w['cwe']} — {w.get('title') or w['cwe']} ({w['cves']} CVEs)")
        if brief.get("cves"):
            parts.append("  Notable CVEs linked to its techniques:")
            for c in brief["cves"][:5]:
                flag = " KEV" if c.get("kev") else ""
                cwes = ", ".join(c.get("cwes") or [])
                weak = f" · {cwes}" if cwes else ""
                parts.append(f"    - {c['cve']} ({c.get('severity') or 'severity n/a'}{flag}{weak})")
        if brief.get("attack_mitigations"):
            parts.append("  ATT&CK mitigations mapped to its techniques:")
            for m in brief["attack_mitigations"][:5]:
                parts.append(f"    - {m['mitigation']} ({m.get('collection') or 'ATT&CK'})")
        if brief.get("mitigations"):
            parts.append("  Profile mitigations:")
            for m in brief["mitigations"][:5]:
                parts.append(f"    - {m['mitigation']}")
        if len(parts) == 2:  # nothing new surfaced (e.g. a technique with no tactics/KEV)
            return {"kg_enabled": False, "enriched_context": None,
                    "kg_status": "in KG, but no multi-hop sections to add"}
        return {"kg_enabled": True, "enriched_context": "\n".join(parts), "kg_status": "graphed"}

