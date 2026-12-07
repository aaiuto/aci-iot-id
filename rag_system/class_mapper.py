"""Build-time LLM-assisted mapping of class labels to ATT&CK techniques and mitigations.

EXPAND -> RETRIEVE -> VERIFY -> MITIGATE; writes class_profiles.json for RAGIntegrator.
Requires a local OpenAI-compatible LLM server; an all-error run restores the prior file.
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from text_utils import norm_key
from embedding_generator import EmbeddingGenerator
from llm_client import LLMClient, LLMError

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"
PROFILES_PATH = ARTIFACTS / "knowledge" / "class_profiles.json"
DB_PATH = DATA / "rag_data" / "vector_store"
# Vector-store sources: name -> Chroma collection (same persistent DB).
SOURCES = {
    "stix": "stix_knowledge_base",
    "nvd": "nvd_knowledge_base",
}
SOURCE_DESC = {
    "stix": "MITRE ATT&CK STIX (attack-stix-data-master: enterprise / ics / mobile)",
    "nvd": "NVD 2.0 CVE feeds (Datasets/nvd; DoS-relevant subset)",
}
# ATT&CK mitigations live in their own collection, separate from the reference stores.
MITIGATIONS_COLLECTION = "mitigation_knowledge_base"
MITIGATION_CHUNKS_PATH = DATA / "rag_data" / "chunks" / "mitigation_chunks.json"

DEFAULT_MAPPING_FILES = [ARTIFACTS / "flow_model" / "label_mapping.pkl", DATA / "label_mapping_merged.pkl"]
DEFAULT_BASE_URL = "http://localhost:1235"
MAX_VERIFY_DESC_CHARS = 500

EXPANSION_SYSTEM = """You are a senior cybersecurity analyst. You are mapping class labels of an IoT network-flow intrusion-detection model to MITRE ATT&CK techniques.

The class labels come from IoT network-flow datasets (ACI-IoT 2023 and a CSE-CIC-IoT family merge). Each flow is described by features such as protocol (TCP/UDP/ICMP/IGMP), source/destination ports, TCP flag counts, packet rates, and byte sizes. Typical labels include DDoS/DoS flood variants, DNS spoofing, Mirai botnet floods, MITM ARP spoofing, reconnaissance scans (host/OS/port), vulnerability scans, slow HTTP attacks (e.g. Slowloris), and dictionary/brute-force login attacks.

Given ONE class label, use your security knowledge to (a) state precisely what the attack is, and (b) produce search keywords that would find the matching reference entry — a MITRE ATT&CK technique or a NVD vulnerability record — in the knowledge base. Keywords should be terms the reference's description would use (e.g. "denial of service", "TCP SYN", "flood", "connection exhaustion", "ARP cache poisoning", "DNS cache poisoning") — include the label itself only if it is a well-known named attack.

Respond with ONLY a JSON object: {"definition": "<one or two precise sentences describing the attack as observed in network traffic>", "keywords": ["3-6 terms"]}"""

VERIFY_SYSTEM = """You are a senior cybersecurity analyst verifying candidate matches between a network-attack class label (from an IoT flow dataset) and reference entries (MITRE ATT&CK techniques and NVD vulnerability records).

A class label may be a specific instance or variant of a general technique (e.g. a "TCP SYN Flood" flow class is an instance of a network-flood technique; a "Slowloris" flow class is an instance of an application-exhaustion technique; a Mirai botnet flood class is an instance of a network-flood technique). Such instance-of / variant-of relationships DO count as matches.

A vulnerability record (NVD) matches when the flaw it documents is what this class of traffic attacks or exploits — e.g. a DNS cache-poisoning vulnerability for a DNS-spoofing class, or a resource-exhaustion vulnerability for a DoS flood class. Judge the attack behaviour described, not the affected software: a vulnerability in an unrelated product type is NOT a match.

A candidate is a match only if a security analyst would cite it to explain this class of traffic. Candidates describing a different attack (even with superficially similar words — e.g. a file-timestamping technique for a DoS class, or a protocol-communication technique for a spoofing class) are NOT matches.

For EACH candidate index, produce one verdict. "evidence" must be a short VERBATIM quote from that candidate's description (null if the candidate does not match). "confidence" is your confidence in your own verdict (0-1).

Respond with ONLY a JSON object: {"verdicts": [{"index": <int>, "match": <bool>, "confidence": <float>, "evidence": <string|null>, "reason": "<one sentence>"}]} with exactly one entry per candidate index."""


MITIGATION_SYSTEM = """You are a senior cybersecurity analyst. A network-attack class label (from an IoT flow dataset) has been mapped to its reference entries, and a set of candidate MITRE ATT&CK mitigations (defensive controls) was retrieved for it.

A mitigation matches when a defence team facing this class of attack would reasonably deploy or configure it to detect, block, or contain the attack (e.g. traffic filtering or rate limiting for a flood class, multi-factor authentication for a credential-attack class, patch management for a class that exploits a known flaw). A mitigation aimed at a different threat is NOT a match, even if its wording is related. Judge the control's purpose, not its name.

For EACH candidate index, produce one verdict. "evidence" must be a short VERBATIM quote from that candidate's description (null if the candidate does not match). "confidence" is your confidence in your own verdict (0-1).

Respond with ONLY a JSON object: {"verdicts": [{"index": <int>, "match": <bool>, "confidence": <float>, "evidence": <string|null>, "reason": "<one sentence>"}]} with exactly one entry per candidate index."""


def load_classes(mapping_files):
    """Collect every label from the given label-mapping pkls, deduped by norm_key.

    Returns an ordered dict: {norm_key: [aliases...]} — Benign excluded.
    """
    classes = {}
    for path in mapping_files:
        mapping = joblib.load(path)
        for label in mapping.values() if isinstance(mapping, dict) else mapping:
            key = norm_key(label)
            if key == "benign":
                continue
            aliases = classes.setdefault(key, [])
            if label not in aliases:
                aliases.append(label)
    return classes


def build_expansion(client, label):
    """Stage 1: LLM world-knowledge expansion of the raw label."""
    data = client.chat_json(EXPANSION_SYSTEM, f"Class label: {label}", max_tokens=1024)
    if not isinstance(data, dict):
        raise LLMError(f"Expansion for {label!r} returned non-object JSON: {str(data)[:200]!r}")
    definition = str(data.get("definition", "")).strip()
    keywords = [str(k) for k in (data.get("keywords") or [])]
    if not definition:
        raise LLMError(f"Expansion for {label!r} produced no definition: {data!r}")
    return definition, keywords


def retrieve_candidates(generator, definition, keywords, top_k, collections):
    """Embed the expansion, dedupe top-k candidates from all sources by id, and sort
    by distance (one embedding model/space makes distances comparable)."""
    query = f"{definition} Keywords: {', '.join(keywords)}"
    seen, candidates = set(), []
    for collection in collections:
        results = generator.query_collection(query, n_results=top_k, collection_name=collection)
        for doc, meta, dist, cid in zip(results["documents"][0], results["metadatas"][0],
                                        results["distances"][0], results["ids"][0]):
            if cid in seen:
                continue
            seen.add(cid)
            candidates.append({
                "id": cid,
                "name": meta.get("name", "?"),
                "source_type": meta.get("source_type", "STIX_DATA"),
                "tactics": meta.get("tactics", ""),
                "distance": round(float(dist), 4),
                "document": doc,
            })
    candidates.sort(key=lambda c: c["distance"])
    return candidates


def build_verify_prompt(label, definition, candidates):
    blocks = []
    for i, c in enumerate(candidates):
        desc = c["document"][:MAX_VERIFY_DESC_CHARS]
        tactics = f"\n   Tactics: {c['tactics']}" if c.get("tactics") else ""
        blocks.append(f"{i}. Name: {c['name']}{tactics}\n   Description: {desc}")
    return (
        f"Class label: {label}\n"
        f"Working definition: {definition}\n\n"
        f"Candidates:\n" + "\n".join(blocks)
    )


def verify_candidates(client, label, definition, candidates, threshold, max_verified):
    """Stage 3: LLM verdict per candidate; keep the confident matches."""
    # Size for a thinking model; chat_json escalates the budget if truncated.
    data = client.chat_json(VERIFY_SYSTEM, build_verify_prompt(label, definition, candidates),
                            max_tokens=8192)
    if isinstance(data, list):            # model omitted the outer object
        data = {"verdicts": data}
    if not isinstance(data, dict):
        data = {}
    verdicts = {}
    for v in data.get("verdicts", []):
        if not isinstance(v, dict) or "index" not in v:
            continue
        try:
            idx = int(v["index"])
        except (TypeError, ValueError):
            continue
        verdicts[idx] = v
    verified = []
    for i, cand in enumerate(candidates):
        v = verdicts.get(i)
        if not v:
            continue
        try:
            match = bool(v.get("match"))
            confidence = float(v.get("confidence", 0.0))
        except (TypeError, ValueError):
            continue
        if match and confidence >= threshold:
            verified.append({
                "name": cand["name"],
                "id": cand["id"],
                "source_type": cand["source_type"],
                "tactics": cand["tactics"],
                "confidence": round(confidence, 3),
                "evidence": v.get("evidence"),
                "reason": v.get("reason"),
                "document": cand["document"],
                "distance": cand["distance"],
            })
    verified.sort(key=lambda v: v["confidence"], reverse=True)
    return verified[:max_verified]


def load_mitigation_chunks(path=MITIGATION_CHUNKS_PATH):
    """Return mitigation chunks, or [] if absent; ``mitigates`` feeds the graph fallback."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return []


def retrieve_mitigations(generator, label, definition, verified, top_k):
    """Retrieve candidate mitigations, biasing the query with verified technique names
    because a mitigation's 'Mitigates:' text lists the techniques it applies to."""
    tech_names = [v["name"] for v in verified if v.get("source_type") != "NVD"]
    query = f"{label}. {definition}"
    if tech_names:
        query += f" Techniques: {', '.join(tech_names[:6])}"
    print(f"Querying {MITIGATIONS_COLLECTION} for: '{query[:80]}'")
    results = generator.query_collection(query, n_results=top_k,
                                         collection_name=MITIGATIONS_COLLECTION)
    seen_ids, seen_names, candidates = set(), set(), []
    for doc, meta, dist, cid in zip(results["documents"][0], results["metadatas"][0],
                                    results["distances"][0], results["ids"][0]):
        name = meta.get("name", "?")
        if cid in seen_ids or name in seen_names:
            continue
        seen_ids.add(cid)
        seen_names.add(name)
        candidates.append({
            "id": cid,
            "name": name,
            "source_type": meta.get("source_type", ""),
            "tactics": meta.get("tactics", ""),
            "distance": round(float(dist), 4),
            "document": doc,
        })
    candidates.sort(key=lambda c: c["distance"])
    return candidates


def build_mitigation_prompt(label, definition, verified, candidates):
    tech_names = ", ".join(v["name"] for v in verified
                            if v.get("source_type") != "NVD") or "none"
    blocks = []
    for i, c in enumerate(candidates):
        tactics = f"\n   Tactics: {c['tactics']}" if c.get("tactics") else ""
        blocks.append(f"{i}. Name: {c['name']}{tactics}\n"
                      f"   Description: {c['document'][:MAX_VERIFY_DESC_CHARS]}")
    return (
        f"Class label: {label}\n"
        f"Working definition: {definition}\n"
        f"Verified techniques: {tech_names}\n\n"
        f"Candidate mitigations:\n" + "\n".join(blocks)
    )


def graph_mitigations(verified, mitigation_chunks, max_mitigations):
    """LLM-free fallback: union ATT&CK mitigations for the verified techniques by STIX id,
    ranked by overlap, capped at ``max_mitigations``."""
    by_id = {c["id"]: c for c in mitigation_chunks}
    tech_index = {}
    for c in mitigation_chunks:
        for ref in c.get("mitigates", []):
            tech_index.setdefault(ref["id"], []).append(c["id"])
    overlap, order = {}, []
    for v in verified:
        if v.get("source_type") == "NVD" or not v.get("id"):
            continue
        for mid in tech_index.get(v["id"], []):
            if mid not in overlap:
                overlap[mid] = 0
                order.append(mid)
            overlap[mid] += 1
    ranked = sorted(order, key=lambda m: (-overlap[m], by_id[m]["name"].lower()))
    out = []
    for mid in ranked[:max_mitigations]:
        c = by_id[mid]
        tactics = c.get("tactics") or []
        out.append({
            "name": c.get("name", "?"),
            "id": mid,
            "source_type": c.get("source_type", ""),
            "tactics": ", ".join(tactics) if isinstance(tactics, list) else str(tactics),
            "confidence": None,
            "document": c.get("content", ""),
            "mitigation_source": "attck-graph",
        })
    return out


def mitigate_stage(client, generator, label, definition, verified, mitigation_chunks, args):
    """Choose mitigations via LLM verdicts, falling back to the ATT&CK graph when the
    LLM fails or nothing is retrieved. Never raises; returns (entries, source)."""
    entries = []
    candidates = retrieve_mitigations(generator, label, definition, verified,
                                      args.mitigations_top)
    if candidates:
        try:
            data = client.chat_json(MITIGATION_SYSTEM,
                                    build_mitigation_prompt(label, definition, verified, candidates),
                                    max_tokens=8192)
            if isinstance(data, list):          # model omitted the outer object
                data = {"verdicts": data}
            verdicts = {}
            for v in (data or {}).get("verdicts", []):
                if not isinstance(v, dict) or "index" not in v:
                    continue
                try:
                    verdicts[int(v["index"])] = v
                except (TypeError, ValueError):
                    continue
            for i, cand in enumerate(candidates):
                v = verdicts.get(i)
                if not v:
                    continue
                try:
                    match = bool(v.get("match"))
                    confidence = float(v.get("confidence", 0.0))
                except (TypeError, ValueError):
                    continue
                if match and confidence >= args.confidence_threshold:
                    entries.append({
                        "name": cand["name"],
                        "id": cand["id"],
                        "source_type": cand["source_type"],
                        "tactics": cand.get("tactics", ""),
                        "confidence": round(confidence, 3),
                        "document": cand["document"],
                        "mitigation_source": "llm",
                    })
            entries.sort(key=lambda e: e["confidence"], reverse=True)
            entries = entries[:args.max_mitigations]
        except LLMError as e:
            print(f"  ! mitigation LLM stage failed ({e}); using the ATT&CK graph instead", flush=True)
            entries = []
    if not entries:
        entries = graph_mitigations(verified, mitigation_chunks, args.max_mitigations)
    source = entries[0]["mitigation_source"] if entries else ""
    return entries, source


def map_mitigations(client, generator, label, stored_profile, mitigation_chunks, args):
    """Recompute only mitigations on top of the stored definition and verified references."""
    profile = dict(stored_profile)
    t0 = time.time()
    mitigations, source = mitigate_stage(client, generator, label,
                                         profile.get("definition", ""),
                                         profile.get("verified", []),
                                         mitigation_chunks, args)
    profile["mitigations"] = mitigations
    if source:
        profile["mitigations_source"] = source
    profile.setdefault("_timings", {})["mitigate"] = round(time.time() - t0, 1)
    return profile


def map_class(client, generator, label, args, mitigation_chunks):
    """Run expand -> retrieve -> verify -> mitigate for one label, timing each stage.
    Partial results survive failures so an abstained class remains diagnosable."""
    profile = {"labels": [label], "definition": "", "keywords": [],
               "candidates": [], "verified": [], "abstained": True}
    timings = {}

    t0 = time.time()
    try:
        definition, keywords = build_expansion(client, label)
    except LLMError as e:
        timings["expand"] = round(time.time() - t0, 1)
        profile["error"] = f"expansion failed: {e}"
        profile["_timings"] = timings
        return profile  # no definition -> retrieval is pointless
    timings["expand"] = round(time.time() - t0, 1)
    profile["definition"], profile["keywords"] = definition, keywords

    t0 = time.time()
    collections = [SOURCES[s] for s in args.sources]
    candidates = retrieve_candidates(generator, definition, keywords, args.top_k, collections)
    timings["retrieve"] = round(time.time() - t0, 1)
    profile["candidates"] = [
        {k: c[k] for k in ("id", "name", "source_type", "tactics", "distance")}
        for c in candidates
    ]

    t0 = time.time()
    try:
        verified = verify_candidates(client, label, definition, candidates[:args.verify_top],
                                     args.confidence_threshold, args.max_verified)
    except LLMError as e:
        # Keep the expansion + nearest candidates: the class is still
        # explained, just not attributed to a technique.
        profile["error"] = f"verification failed: {e}"
    else:
        profile["verified"] = verified
        profile["abstained"] = len(verified) == 0
    timings["verify"] = round(time.time() - t0, 1)

    t0 = time.time()
    mitigations, mitigation_source = mitigate_stage(
        client, generator, label, definition, profile.get("verified", []),
        mitigation_chunks, args)
    profile["mitigations"] = mitigations
    if mitigation_source:
        profile["mitigations_source"] = mitigation_source
    timings["mitigate"] = round(time.time() - t0, 1)

    profile["_timings"] = timings
    return profile


SAVE_LOCK = threading.Lock()  # serializes profile-file writes under --workers


def save_profiles(path, meta, classes):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write: incremental saves must not corrupt the file on a crash.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"meta": meta, "classes": classes}, indent=2))
    os.replace(tmp, path)


def process_class(client, generator, key, aliases, args, stored, meta, i, total,
                  mitigation_chunks):
    """Map one class, print progress, and save incrementally; thread-safe via SAVE_LOCK."""
    label = aliases[0]
    t_start = time.time()
    print(f"[{i}/{total}] {label} ...", flush=True)
    if args.mitigations_only:
        # Stored profile is the input here; failures leave it untouched.
        stored_profile = stored.get(key)
        if stored_profile is None or not stored_profile.get("verified"):
            print(f"  ! {label}: no verified references to derive mitigations from; left unchanged", flush=True)
            return
        try:
            profile = map_mitigations(client, generator, label, stored_profile,
                                       mitigation_chunks, args)
        except Exception as e:
            print(f"  ! {label}: mitigation stage failed ({e}); left unchanged", flush=True)
            return
        profile["labels"] = sorted(set(aliases) | set(profile.get("labels", [])))
        with SAVE_LOCK:
            stored[key] = profile
            save_profiles(PROFILES_PATH, meta, stored)
        mit = ", ".join(m["name"] for m in profile.get("mitigations", [])) or "none"
        print(f"  -> {label}: mitigations: {mit} | total {time.time() - t_start:.0f}s", flush=True)
        return
    try:
        profile = map_class(client, generator, label, args, mitigation_chunks)
    except Exception as e:  # any stage failure: record it, don't kill the run
        print(f"  ! {label}: mapping failed ({e}); marking abstained", flush=True)
        profile = {
            "labels": aliases, "definition": "", "keywords": [],
            "candidates": [], "verified": [], "abstained": True,
            "error": f"{type(e).__name__}: {e}",
        }
    profile["labels"] = sorted(set(aliases) | set(profile.get("labels", [])))
    t = profile.get("_timings", {})
    if t:
        print(f"  [timings] {label}: expand {t.get('expand')}s | retrieve {t.get('retrieve')}s | "
              f"verify {t.get('verify')}s | mitigate {t.get('mitigate')}s | "
              f"total {time.time() - t_start:.0f}s", flush=True)
    with SAVE_LOCK:
        stored[key] = profile
        save_profiles(PROFILES_PATH, meta, stored)
    names = ", ".join(v["name"] for v in profile["verified"]) or "ABSTAIN (no verified match)"
    mit = ", ".join(m["name"] for m in profile.get("mitigations", [])) or "none"
    print(f"  -> {label}: {names} | mitigations: {mit}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--classes", nargs="*", default=None,
                        help="Map only these labels (default: all classes in the label mappings).")
    parser.add_argument("--label-mappings", nargs="*", default=[str(p) for p in DEFAULT_MAPPING_FILES])
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible server URL.")
    parser.add_argument("--model", default=None, help="Model id (default: first model the server reports).")
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY"),
                        help="Bearer token for the LLM server (default: $LLM_API_KEY; "
                             "omit for unauthenticated local servers like LM Studio).")
    parser.add_argument("--timeout", type=int, default=900,
                        help="Per-request LLM timeout in seconds. Raise it for thinking models "
                             "under --workers parallel load (default 900).")
    parser.add_argument("--no-thinking", action="store_true",
                        help='Send reasoning_effort="none" so Qwen3-series models skip hidden '
                             "reasoning. Without it, thinking models burn most of the token budget "
                             "on reasoning (runs 3-10x slower, more abstentions).")
    parser.add_argument("--sources", nargs="*", default=list(SOURCES), choices=sorted(SOURCES),
                        help="Vector stores to retrieve from (default: stix nvd).")
    parser.add_argument("--top-k", type=int, default=10, help="Candidates to retrieve per class per source.")
    parser.add_argument("--verify-top", type=int, default=5,
                        help="How many retrieved candidates the LLM verifies in one call.")
    parser.add_argument("--confidence-threshold", type=float, default=0.7)
    parser.add_argument("--max-verified", type=int, default=3, help="Max techniques kept per class profile.")
    parser.add_argument("--mitigations-only", action="store_true",
                        help="Keep each class's stored definition and verified references; "
                             "only (re)compute its mitigations and merge them into the profile file.")
    parser.add_argument("--mitigations-top", type=int, default=10,
                        help="Mitigation candidates to retrieve per class (default 10).")
    parser.add_argument("--max-mitigations", type=int, default=5,
                        help="Max mitigations kept per class profile (default 5).")
    parser.add_argument("--resume", action="store_true", help="Skip classes already present in the profile file.")
    parser.add_argument("--force", action="store_true", help="Re-map classes even if present in the profile file.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Map classes in parallel (each worker = one in-flight LLM request). "
                             "Use up to the model's PARALLEL limit (LM Studio: `lms ps`).")
    args = parser.parse_args()

    print(f"Connecting to LLM at {args.base_url} ...")
    try:
        client = LLMClient(base_url=args.base_url, model=args.model, timeout=args.timeout,
                           reasoning_effort="none" if args.no_thinking else None,
                           api_key=args.api_key)
    except LLMError as e:
        print(f"ERROR: {e}")
        return 1
    print(f"Using model: {client.model} (thinking {'off' if args.no_thinking else 'on'})")

    # Preflight the model with a real request: /v1/models alone cannot detect an
    # unloaded model or a server that dies mid-run. Fail before writing profiles.
    print("Preflight: probing the LLM with a tiny request ...", flush=True)
    try:
        client.chat("You are a connectivity check. Reply with the single word: ok.",
                    "ping", max_tokens=128)
    except LLMError as e:
        print(f"ERROR: LLM preflight failed: {e}", flush=True)
        print("Nothing was written. Make sure the model is loaded and the server")
        print("stays up for the whole run (`lms server status`), then re-run.")
        return 1

    generator = EmbeddingGenerator(db_path=str(DB_PATH))
    mitigation_chunks = load_mitigation_chunks()
    if mitigation_chunks:
        print(f"Mitigation corpus: {len(mitigation_chunks)} ATT&CK mitigations ({MITIGATIONS_COLLECTION})")
    else:
        print(f"WARNING: no mitigation chunks found ({MITIGATION_CHUNKS_PATH}); the mitigation "
              "stage will stay empty until mitigation_chunker.py is run.")

    classes = load_classes([Path(p) for p in args.label_mappings])
    if args.classes:
        wanted = {norm_key(c) for c in args.classes}
        raw_by_key = {norm_key(c): c for c in args.classes}
        classes = {k: v for k, v in classes.items() if k in wanted or k in {norm_key(a) for a in args.classes}}
        missing = wanted - set(classes)
        if missing:
            classes.update({k: [raw_by_key[k]] for k in sorted(missing)})
            print(f"Note: {sorted(missing)} not found in label mappings; mapping anyway.")
    if not classes:
        print("Nothing to map (no non-benign classes found).")
        return 0

    # Resume: load existing profiles so we can skip finished classes / merge incrementally.
    meta = {
        "model": client.model,
        "base_url": args.base_url,
        "stores": [SOURCES[s] for s in args.sources],
        "chunk_source": " + ".join(SOURCE_DESC[s] for s in args.sources),
        "confidence_threshold": args.confidence_threshold,
        "thinking": "off" if args.no_thinking else "on",
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    # Incremental modes load existing profiles; a plain full run rewrites the file.
    stored = {}
    stored_meta = None
    if (args.resume or args.force or args.classes or args.mitigations_only) and PROFILES_PATH.exists():
        file_data = json.loads(PROFILES_PATH.read_text())
        stored = file_data.get("classes", {})
        stored_meta = file_data.get("meta")
    if args.mitigations_only and stored_meta:
        # Keep the original reference meta; only the mitigation stage gets a new stamp.
        meta = dict(stored_meta)
    meta["mitigations"] = {
        "collection": MITIGATIONS_COLLECTION,
        "model": client.model,
        "thinking": "off" if args.no_thinking else "on",
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    # --mitigations_only augments existing profiles; classes without one are skipped.
    todo = {}
    for k, v in classes.items():
        if args.mitigations_only:
            if k in stored:
                todo[k] = v
        elif k not in stored or args.force:
            todo[k] = v
        elif args.resume:
            continue
        else:
            todo[k] = v

    print(f"Mapping {len(todo)} class(es): {', '.join(todo.keys())}\n")

    # Snapshot profiles so an all-error run (server died mid-run) can restore them.
    backup = PROFILES_PATH.read_text() if PROFILES_PATH.exists() else None

    items = list(todo.items())
    if args.workers > 1:
        # LM Studio batches concurrent requests; embeddings and Chroma are thread-safe for queries.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(
                lambda pair: process_class(client, generator, pair[1][0], pair[1][1],
                                           args, stored, meta, pair[0], len(items),
                                           mitigation_chunks),
                [(i, it) for i, it in enumerate(items, 1)]))
    else:
        for i, (key, aliases) in enumerate(items, 1):
            process_class(client, generator, key, aliases, args, stored, meta, i, len(items),
                          mitigation_chunks)

    errored = [p for p in stored.values() if p.get("error")]
    if not args.mitigations_only and stored and len(errored) == len(stored) and backup is not None:
        # All classes errored: restore the pre-run profiles over the error file.
        sample = next(iter(stored.values()))["error"][:160]
        PROFILES_PATH.write_text(backup)
        print(f"\nFATAL: every class failed (e.g. {sample!r}).")
        print(f"Restored the pre-run {PROFILES_PATH}; nothing was lost.")
        return 1

    print(f"\nProfiles written to {PROFILES_PATH}")
    print(f"Total classes: {len(stored)} | "
          f"mapped: {sum(1 for p in stored.values() if not p['abstained'])} | "
          f"abstained: {sum(1 for p in stored.values() if p['abstained'])} | "
          f"errored: {len(errored)}")
    if any("mitigations" in p for p in stored.values()):
        n_llm = sum(1 for p in stored.values() if p.get("mitigations_source") == "llm")
        n_graph = sum(1 for p in stored.values() if p.get("mitigations_source") == "attck-graph")
        print(f"With mitigations: {sum(1 for p in stored.values() if p.get('mitigations'))} "
              f"(llm-verified: {n_llm}, attck-graph fallback: {n_graph})")
    for key, p in sorted(stored.items()):
        if p["abstained"]:
            print(f"  ABSTAIN: {', '.join(p['labels'])}")
    print("\nAbstained classes are your shopping list: acquire/curate source material")
    print("for them, then re-run with --force to re-map.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
