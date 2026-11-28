import json
import os
import glob
from pathlib import Path

# Paths are anchored to the project root (two levels up) so the build works
# from any CWD; all knowledge-base material lives in Datasets/.
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Datasets"


class STIXChunker:
    """Parses STIX bundles into a unified chunk format for RAG."""

    def __init__(self, source_dir):
        """Args: source_dir (root directory of the STIX data)."""
        self.source_dir = Path(source_dir)
        self.chunks = []
        self.seen_ids = set()

    def parse_stix_file(self, file_path):
        """Parses a single STIX bundle and extracts attack-pattern objects."""
        print(f"Processing: {file_path}")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                bundle = json.load(f)

            if not isinstance(bundle, dict) or 'objects' not in bundle:
                return

            for obj in bundle['objects']:
                if obj.get('type') == 'attack-pattern':
                    self._process_attack_pattern(obj)

        except Exception as e:
            print(f"Error parsing {file_path}: {e}")

    def _process_attack_pattern(self, obj):
        """Transforms an attack-pattern object into a standardized chunk."""
        obj_id = obj.get('id')

        # Avoid duplicate objects across different versions/collections
        if obj_id in self.seen_ids:
            return

        self.seen_ids.add(obj_id)

        name = obj.get('name', 'Unknown Technique')
        description = obj.get('description', '')

        # Tactics come from ``phase_name`` of MITRE ATT&CK ``kill_chain_phases``;
        # dedupe so cross-domain techniques mapping to one tactic appear once.
        tactics = []
        for phase in obj.get('kill_chain_phases', []):
            if not isinstance(phase, dict):
                continue
            chain = (phase.get('kill_chain_name') or '').lower()
            if chain and chain != 'mitre-attack':
                continue
            value = (phase.get('phase_name') or '').strip()
            if value and value not in tactics:
                tactics.append(value)

        tactic_str = ', '.join(tactics)
        chunk = {
            "id": obj_id,
            "name": name,
            "description": description,
            "tactics": tactics,
            "source_type": obj.get('x_mitre_collection', 'STIX_DATA'), # Metadata for filtering
            # ``content`` is embedded, so append tactics only when present (no dangling tail).
            "content": f"Technique: {name}. Description: {description}." +
                       (f" Tactics: {tactic_str}" if tactic_str else "")
        }

        self.chunks.append(chunk)

    def run(self, output_path):
        """Finds all JSON files in source_dir and runs the parsing."""
        print(f"Scanning for STIX files in: {self.source_dir}")
        
        json_files = glob.glob(str(self.source_dir / "**/*.json"), recursive=True)
        print(f"Found {len(json_files)} potential JSON files.")

        for file_path in json_files:
            # Avoid processing the index.json or our own outputs
            if "index.json" in file_path or "stix_chunks" in file_path:
                continue
            self.parse_stix_file(file_path)

        print(f"Parsing complete. Extracted {len(self.chunks)} unique attack patterns.")

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.chunks, f, indent=4)
        print(f"Successfully saved chunks to: {output_path}")

if __name__ == "__main__":
    SOURCE_DIR = DATA / "attack-stix-data-master"
    OUTPUT_FILE = DATA / "rag_data" / "chunks" / "stix_chunks.json"

    chunker = STIXChunker(SOURCE_DIR)
    chunker.run(OUTPUT_FILE)
