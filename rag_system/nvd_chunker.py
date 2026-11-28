"""
Chunker for NVD 2.0 CVE feeds, the vulnerability source of the RAG knowledge base.

Keep a CVE if its CWE is in the DoS family or its description matches attack keywords
(the keyword path catches older CVEs tagged NVD-CWE-Other). KEV entries are flagged,
and KEV-only CVEs are added; chunks use stix_chunker.py's schema with source_type NVD.
"""

import argparse
import json
import re
import time
from pathlib import Path

# Paths are anchored to the project root (two levels up) so the build works
# from any CWD; all data lives in Datasets/.
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Datasets"
CVE_DIR = DATA / "nvd" / "cves"
CVE_GLOB = "nvdcve-2.0-*.json"
KEV_PATH = DATA / "nvd" / "kev.json"
DEFAULT_OUTPUT = DATA / "rag_data" / "chunks" / "nvd_chunks.json"

# DoS-family CWEs: vulnerabilities about uncontrolled resource consumption.
DOS_CWE = {
    "400": "Uncontrolled Resource Consumption",
    "401": "Unchecked Resource Allocation",
    "248": "Uncaught Exception",
    "252": "Unchecked Stack Consumption During String Operation",
    "770": "Allocation of Resources Without Limits or Throttling",
    "772": "Missing Limit on Number of Resource Allocations",
    "835": "Loop with Unreachable Exit Condition",
}

# Attack keywords the model detects; "scan" is excluded because most mentions are
# scanner products, not reconnaissance attack classes.
KEYWORD_RE = re.compile(
    r"denial of service|\bDoS\b|\bDDoS\b|flood|spoof|poison|amplification"
    r"|brute force|dictionary attack|exhaust|slow ?HTTP|slowloris|crash",
    re.I,
)

_CWE_ID = re.compile(r"(?:NVD-)?CWE-(\d+)")


def _description(cve):
    for d in cve.get("descriptions") or []:
        if d.get("lang") == "en":
            return d.get("value", "")
    return ""


def _cwe_entries(cve):
    """Ordered, deduped (cwe_number, display-string) pairs; DoS-family CWEs are named."""
    out = []
    for w in cve.get("weaknesses") or []:
        for d in w.get("description") or []:
            m = _CWE_ID.match(d.get("value", ""))
            if not m:
                continue  # NVD-CWE-Other / Needs-Info: nothing useful
            num = m.group(1)
            if any(n == num for n, _ in out):
                continue
            name = DOS_CWE.get(num)
            out.append((num, f"CWE-{num} ({name})" if name else f"CWE-{num}"))
    return out


def _severity(cve):
    """Best available CVSS summary: highest-version primary vector, else first entry."""
    metrics = cve.get("metrics") or {}
    for key in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        entries = metrics.get(key) or []
        if not entries:
            continue
        m = next((e for e in entries if e.get("type") == "Primary"), entries[0])
        data = m.get("cvssData") or {}
        score = data.get("baseScore")
        if score is None:
            continue
        sev = data.get("baseSeverity")
        if not sev and key == "cvssMetricV2":  # v2 vectors carry no severity label
            sev = ("CRITICAL" if score >= 9 else "HIGH" if score >= 7
                   else "MEDIUM" if score >= 4 else "LOW" if score > 0 else "NONE")
        vector = data.get("vectorString", "")
        return f"{score} {sev} ({vector})".strip()
    return ""


def _affected(cve, cap=5):
    """Up to `cap` 'vendor product' names from the affected field / CPE matches."""
    prods, seen = [], set()
    for a in cve.get("affected") or []:
        vendor, product = a.get("vendor"), a.get("product")
        if vendor and product and product != "*":
            s = f"{vendor} {product}"
            if s not in seen:
                seen.add(s)
                prods.append(s)
    if not prods:
        for cfg in cve.get("configurations") or []:
            for node in cfg.get("nodes") or []:
                for cm in node.get("cpeMatch") or []:
                    parts = (cm.get("criteria") or "").split(":")
                    # cpe:2.3:<part>:vendor:product:version:...
                    if len(parts) >= 5 and parts[4] and parts[4] != "*":
                        s = f"{parts[3]} {parts[4]}"
                        if s not in seen:
                            seen.add(s)
                            prods.append(s)
                    if len(prods) >= cap * 2:
                        break
    return ", ".join(prods[:cap])


def build_chunk(cve_id, desc, cwe_entries, sev, affected, kev=False):
    parts = [f"Vulnerability: {cve_id}. Description: {desc}"]
    if cwe_entries:
        parts.append("Weakness: " + "; ".join(d for _, d in cwe_entries))
    if sev:
        parts.append("Severity: " + sev)
    if affected:
        parts.append("Affected: " + affected)
    if kev:
        parts.append("Known to be exploited in the wild (CISA KEV)")
    return {
        "id": cve_id,
        "name": cve_id,
        "description": desc,
        "tactics": [],  # the CWE is carried in content, where the mapper can see it
        "source_type": "NVD",
        "content": " ".join(p.rstrip(". ") + "." for p in parts),
    }


def _kev_index():
    """{CVE-id: kev-entry} from Datasets/nvd/kev.json, or {} if absent."""
    if not KEV_PATH.exists():
        return {}
    data = json.loads(KEV_PATH.read_text())
    entries = data.get("vulnerabilities") or data.get("cves") or []
    return {e["cveID"].upper(): e for e in entries if e.get("cveID")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT),
                        help=f"Chunk JSON output path (default: {DEFAULT_OUTPUT}).")
    parser.add_argument("--no-filter", action="store_true",
                        help="Keep every CVE (no relevance filter).")
    parser.add_argument("--stats", action="store_true",
                        help="Measure the filter and print the breakdown; do not write an output file.")
    args = parser.parse_args()

    kev_index = {} if args.no_filter else _kev_index()
    chunks = []
    total = kept = kev_attached = kev_only = 0
    by_reason = {"both": 0, "cwe": 0, "keyword": 0}
    samples = {"both": [], "cwe": [], "keyword": []}
    seen_cve = set()

    t_start = time.time()
    for path in sorted(CVE_DIR.glob(CVE_GLOB)):
        t0 = time.time()
        data = json.loads(path.read_text())
        file_total = file_kept = 0
        for v in data.get("vulnerabilities") or []:
            cve = v.get("cve") or v  # 2.0 nests under 'cve'; 1.1 was flat
            cve_id = (cve.get("id") or v.get("id") or "").upper()
            if not cve_id:
                continue
            seen_cve.add(cve_id)
            file_total += 1

            desc = _description(cve)
            cwe_entries = _cwe_entries(cve)
            cwe_hit = any(num in DOS_CWE for num, _ in cwe_entries)
            kw_hit = bool(KEYWORD_RE.search(desc))
            if args.no_filter:
                reason = None
            elif cwe_hit and kw_hit:
                reason = "both"
            elif cwe_hit:
                reason = "cwe"
            elif kw_hit:
                reason = "keyword"
            else:
                reason = None
            if reason is None and not args.no_filter:
                continue
            if reason:
                by_reason[reason] += 1
                if len(samples[reason]) < 3:
                    samples[reason].append(cve_id)

            file_kept += 1
            kev = cve_id in kev_index
            if kev:
                kev_attached += 1
            chunks.append(build_chunk(
                cve_id, desc, cwe_entries, _severity(cve), _affected(cve), kev=kev))
        total += file_total
        kept += file_kept
        print(f"{path.name}: {file_total} CVEs, {file_kept} kept ({time.time() - t0:.0f}s)")
        del data

    # Add KEV-only CVEs newer than the feed snapshot if their description passes.
    for cve_id, e in kev_index.items():
        if cve_id in seen_cve:
            continue
        desc = e.get("shortDescription") or ""
        if not args.no_filter and not KEYWORD_RE.search(desc):
            continue
        kev_name = e.get("vulnerabilityName") or ""
        chunks.append({
            "id": cve_id, "name": cve_id, "description": desc,
            "tactics": [], "source_type": "NVD",
            "content": f"Vulnerability: {cve_id}. Description: {desc}. "
                       f"Known to be exploited in the wild (CISA KEV: {kev_name}).",
        })
        kev_only += 1

    scanned = total + kev_only
    print(f"\nDone in {time.time() - t_start:.0f}s. Relevance filter: "
          f"{'disabled' if args.no_filter else 'on'}")
    if args.no_filter:
        print(f"Total CVE records: {scanned} | all kept: {kept + kev_only}")
    else:
        print(f"Total CVEs scanned: {scanned} | kept: {kept + kev_only} "
              f"({(kept + kev_only) / max(scanned, 1) * 100:.1f}%)")
        print(f"  by rule: DoS-CWE+keyword {by_reason['both']} | "
              f"DoS-CWE only {by_reason['cwe']} | keyword only {by_reason['keyword']}")
    print(f"KEV entries attached to kept CVEs: {kev_attached} | KEV-only chunks added: {kev_only}")

    if args.stats:
        print("\nSample kept CVEs:")
        print(f"  via DoS-CWE (+keyword): {', '.join(samples['both']) or '-'}")
        print(f"  via DoS-CWE:            {', '.join(samples['cwe']) or '-'}")
        print(f"  via keywords:           {', '.join(samples['keyword']) or '-'}")
        return 0

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(chunks, indent=2))
    print(f"\nWrote {len(chunks)} chunks to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
