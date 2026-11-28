"""Build mitigation chunks from the latest ATT&CK bundles for the RAG layer.

One chunk per live course-of-action records its description and the techniques it
counters; deprecated and revoked objects are skipped. class_mapper.py retrieves
these chunks for LLM verification or the STIX-id graph fallback.
"""

import json
from pathlib import Path

# Paths are anchored to the project root (two levels up) so the build works
# from any CWD; all knowledge-base material lives in Datasets/.
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Datasets"

# ATT&CK domain -> source_type label stamped on the chunks.
DOMAINS = {
    "enterprise": "ATT&CK",
    "ics": "ATT&CK ICS",
    "mobile": "ATT&CK Mobile",
}


def latest_bundle(source_dir: Path, domain: str) -> Path:
    """Newest versioned bundle for a domain; the unversioned copy is ignored."""
    prefix = f"{domain}-attack-"
    candidates = []
    for f in (source_dir / f"{domain}-attack").glob(f"{prefix}*.json"):
        version = f.name[len(prefix):-len(".json")]
        try:
            key = tuple(int(x) for x in version.split("."))
        except ValueError:
            continue
        candidates.append((key, f))
    if not candidates:
        raise FileNotFoundError(f"no versioned {domain} bundle in {source_dir / f'{domain}-attack'}")
    return max(candidates)[1]


class MitigationChunker:
    """Parses the latest ATT&CK STIX bundles into mitigation chunks."""

    def __init__(self):
        self.chunks = []
        self.seen_ids = set()

    def parse_bundle(self, file_path, source_type):
        print(f"Processing: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            bundle = json.load(f)
        objects = bundle.get("objects", [])
        patterns = {o.get("id"): o for o in objects if o.get("type") == "attack-pattern"}
        # 'mitigates' edges: course-of-action (source) -> attack-pattern (target)
        edges = {}
        for o in objects:
            if o.get("type") == "relationship" and o.get("relationship_type") == "mitigates":
                edges.setdefault(o.get("source_ref"), []).append(o.get("target_ref"))

        live = deprecated = 0
        for o in objects:
            if o.get("type") != "course-of-action":
                continue
            if o.get("x_mitre_deprecated") or o.get("revoked"):
                deprecated += 1
                continue
            obj_id = o.get("id")
            if obj_id in self.seen_ids:
                continue
            self.seen_ids.add(obj_id)
            self._process_mitigation(o, patterns, edges, source_type)
            live += 1
        print(f"  {source_type}: {live} live mitigations ({deprecated} deprecated/revoked skipped)")

    def _process_mitigation(self, obj, patterns, edges, source_type):
        name = obj.get("name", "Unknown Mitigation")
        description = (obj.get("description") or "").strip()

        tech_names, tech_refs, tactics, seen = [], [], [], set()
        for tid in edges.get(obj.get("id"), []):
            p = patterns.get(tid)
            if p is None:
                continue
            tname = p.get("name", "")
            if tname and tname not in tech_names:
                tech_names.append(tname)
                tech_refs.append({"id": tid, "name": tname})
            for phase in p.get("kill_chain_phases") or []:
                ph = phase.get("name")
                if ph and ph not in seen:
                    seen.add(ph)
                    tactics.append(ph)

        self.chunks.append({
            "id": obj.get("id"),
            "name": name,
            "description": description,
            "tactics": tactics,
            "source_type": source_type,
            "mitigates": tech_refs,
            "content": (f"Mitigation: {name}. Description: {description}. "
                        f"Mitigates: {', '.join(tech_names) if tech_names else 'n/a'}"),
        })

    def save(self, output_path):
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.chunks, indent=4))
        print(f"Saved {len(self.chunks)} mitigation chunks to {out}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build the ATT&CK mitigation chunk file.")
    parser.add_argument("--source-dir", default=str(DATA / "attack-stix-data-master"))
    parser.add_argument("--output", default=str(DATA / "rag_data" / "chunks" / "mitigation_chunks.json"))
    a = parser.parse_args()

    source_dir = Path(a.source_dir)
    chunker = MitigationChunker()
    for domain, source_type in DOMAINS.items():
        try:
            bundle = latest_bundle(source_dir, domain)
        except FileNotFoundError as e:
            print(f"Skipping {domain}: {e}")
            continue
        chunker.parse_bundle(bundle, source_type)
    chunker.save(a.output)
