"""Engine-agnostic Cypher for the knowledge graph.

Queries use aliased RETURN names and avoid list slicing (Kuzu 0.11 rejects it), so
callers truncate in Python and no per-engine shims are needed. Params are ``$``-prefixed.
The flow queries come in two reversible variants: the legacy :Flow node model and
the new (:Host)-[:FLOWS_TO]->(:Host) relationship model.
"""

from types import SimpleNamespace

from .flow_model import RELATIONSHIP, get_flow_model

#: Which ATT&CK tactics are implicated by a predicted class, and how.
ACTIVE_TACTICS = """
MATCH (c:AttackClass {name: $cls})-[i:INSTANCE_OF]->(t:Technique)-[u:USES]->(tac:Tactic)
RETURN tac.name AS tactic, count(DISTINCT t) AS techniques, collect(DISTINCT t.name) AS techniques_sample
ORDER BY techniques DESC, tactic
"""

#: Shared-technique explanation: other classes that share an instance-of technique.
SHARED_CLASSES = """
MATCH (c:AttackClass {name: $cls})-[i:INSTANCE_OF]->(t:Technique)<-[j:INSTANCE_OF]-(other:AttackClass)
WHERE other.name <> $cls
RETURN other.name AS other, other.label AS other_label, other.dataset AS other_dataset, t.name AS shared_technique
ORDER BY other.name
"""

#: CISA-known-exploited vulnerabilities tied to the class's techniques via HAS_COMPONENT:
#: exact endpoint membership, not a substring test on a comma-joined string.
#: The weak spots (CWE nodes) are collected, not joined as extra rows, so one CVE
#: stays one result even when it exploits several weaknesses.
KEV_RELATED = """
MATCH (c:AttackClass {name: $cls})-[i:INSTANCE_OF]->(t:Technique)
MATCH (v:CVE)-[:HAS_COMPONENT]->(t) WHERE v.kev = true
OPTIONAL MATCH (v)-[:EXPLOITS]->(cwe:CWE)
WITH v, t, collect(DISTINCT cwe.name) AS cwes
RETURN v.id AS cve, v.name AS name, v.kev_name AS kev_name, v.severity AS severity,
       t.name AS technique, cwes
ORDER BY v.id
"""

#: Class-specific mitigations from the 27b runtime profile, stored as a
#: comma-separated string on the AttackClass node.
CLASS_PROFILE_MITIGATIONS = """
MATCH (c:AttackClass {name: $cls})
RETURN c.mitigations AS profile_mitigations
"""

#: ATT&CK Mitigation nodes actually linked to the class's techniques. Kept
#: separate from the profile string so the UI can show both provenance sources.
CLASS_MITIGATIONS = """
MATCH (c:AttackClass {name: $cls})-[:INSTANCE_OF]->(t:Technique)<-[:MITIGATES]-(m:Mitigation)
RETURN m.name AS mitigation, m.collection AS collection, m.summary AS summary,
       collect(DISTINCT t.name) AS techniques
ORDER BY mitigation
"""

#: Top CVEs tied to the class's techniques, KEV first. `cwes` comes from the CWE
#: nodes via EXPLOITS; LIMIT keeps this bounded for classes with very broad
#: component lists (some map to tens of thousands of CVEs).
CLASS_CVES = """
MATCH (c:AttackClass {name: $cls})-[:INSTANCE_OF]->(t:Technique)<-[:HAS_COMPONENT]-(v:CVE)
OPTIONAL MATCH (v)-[:EXPLOITS]->(cwe:CWE)
WITH v, t, collect(DISTINCT cwe.name) AS cwes
RETURN v.id AS cve, v.name AS name, v.severity AS severity,
       v.kev AS kev, cwes, t.name AS technique
ORDER BY v.kev DESC, v.id
LIMIT 12
"""

#: Weakness hotspots: which CWE nodes concentrate the CVEs linked to this class.
#: Answers "what kind of bug is actually driving this threat" rather than just
#: listing CVE identifiers.
CLASS_WEAKNESSES = """
MATCH (c:AttackClass {name: $cls})-[:INSTANCE_OF]->(t:Technique)<-[:HAS_COMPONENT]-(v:CVE)
MATCH (v)-[:EXPLOITS]->(cwe:CWE)
WITH cwe.name AS cwe, cwe.title AS title, count(DISTINCT v) AS cves
RETURN cwe, title, cves
ORDER BY cves DESC, cwe
LIMIT 8
"""

#: The class's verified ATT&CK techniques, for display.
CLASS_TECHNIQUES = """
MATCH (c:AttackClass {name: $cls})-[i:INSTANCE_OF]->(t:Technique)
RETURN t.name AS technique, t.code AS code, t.summary AS summary
ORDER BY t.name
"""

#: One-row profile summary for a class (graceful-miss returns an empty list).
CLASS_EXISTS = "MATCH (c:AttackClass {name: $cls}) RETURN c.name AS name, c.dataset AS dataset, c.label AS label"

#: Tactics active in the window and the hosts involved; a single forward path is used
#: because Kuzu does not bind variables across separate MATCH clauses.
ACTIVE_TACTICS_IN_WINDOW = """
MATCH (h:Host)<-[:FROM]-(f:Flow)-[:PREDICTED_IN]->(c:AttackClass)-[:INSTANCE_OF]->(t:Technique)-[:USES]->(tac:Tactic)
WHERE f.ts >= $since AND f.confidence >= $min_conf
RETURN tac.name AS tactic,
       count(DISTINCT h) AS hosts,
       collect(DISTINCT h.ip) AS sample_hosts
ORDER BY hosts DESC, tactic
"""

#: Tactic-level breakdown of *attacks only* in the window.
ATTACK_TACTICS_IN_WINDOW = """
MATCH (h:Host)<-[:FROM]-(f:Flow)-[:PREDICTED_IN]->(c:AttackClass)-[:INSTANCE_OF]->(t:Technique)-[:USES]->(tac:Tactic)
WHERE f.ts >= $since AND f.predicted <> 'benign' AND f.confidence >= $min_conf
RETURN tac.name AS tactic,
       count(DISTINCT h) AS hosts,
       count(DISTINCT f.flow_id) AS flows
ORDER BY hosts DESC, tactic
"""

#: Top targeted hosts (with their subnet supernode) in the window. The filters
#: must precede OPTIONAL MATCH: a WHERE after it constrains only the optional
#: pattern, silently letting every flow through when the host has no Subnet.
TOP_TARGETED_IN_WINDOW = """
MATCH (h:Host)<-[:TO]-(f:Flow)-[:PREDICTED_IN]->(c:AttackClass)
WHERE f.ts >= $since AND f.predicted <> 'benign' AND f.confidence >= $min_conf
OPTIONAL MATCH (h)-[:BELONGS_TO]->(sn:Subnet)
RETURN h.ip AS host, sn.name AS subnet, count(DISTINCT f.flow_id) AS flows
ORDER BY flows DESC, host
"""

#: Subnet-level rollup: which network segments absorb the attacks, how many
#: distinct victims they contain, and which classes are hitting them.
TOP_SUBNETS_IN_WINDOW = """
MATCH (sn:Subnet)<-[:BELONGS_TO]-(h:Host)<-[:TO]-(f:Flow)-[:PREDICTED_IN]->(c:AttackClass)
WHERE f.ts >= $since AND f.predicted <> 'benign' AND f.confidence >= $min_conf
RETURN sn.name AS subnet, count(DISTINCT h.ip) AS hosts,
       count(DISTINCT f.flow_id) AS flows, collect(DISTINCT c.name) AS classes
ORDER BY flows DESC, subnet
"""

# --- Reversible relationship-property variants --------------------------------
# The :FLOW relationship carries the flow's properties (including the resolved
# `class` key). Joining to AttackClass is a property equality join, not a third
# edge: a relationship has only two endpoints. The aggregate :USED_CLASS /
# :TARGETED_BY edges anchor the KG chain in the browser graph view.

ACTIVE_TACTICS_IN_WINDOW_REL = """
MATCH (h:Host)-[f:FLOWS_TO]->(:Host),
      (c:AttackClass {name: f.class})-[:INSTANCE_OF]->(t:Technique)-[:USES]->(tac:Tactic)
WHERE f.ts >= $since AND f.confidence >= $min_conf
RETURN tac.name AS tactic,
       count(DISTINCT h) AS hosts,
       collect(DISTINCT h.ip) AS sample_hosts
ORDER BY hosts DESC, tactic
"""

ATTACK_TACTICS_IN_WINDOW_REL = """
MATCH (h:Host)-[f:FLOWS_TO]->(:Host),
      (c:AttackClass {name: f.class})-[:INSTANCE_OF]->(t:Technique)-[:USES]->(tac:Tactic)
WHERE f.ts >= $since AND f.predicted <> 'benign' AND f.confidence >= $min_conf
RETURN tac.name AS tactic,
       count(DISTINCT h) AS hosts,
       count(DISTINCT f.flow_id) AS flows
ORDER BY hosts DESC, tactic
"""

TOP_TARGETED_IN_WINDOW_REL = """
MATCH (h:Host)<-[f:FLOWS_TO]-(:Host),
      (c:AttackClass {name: f.class})
WHERE f.ts >= $since AND f.predicted <> 'benign' AND f.confidence >= $min_conf
OPTIONAL MATCH (h)-[:BELONGS_TO]->(sn:Subnet)
RETURN h.ip AS host, sn.name AS subnet, count(DISTINCT f.flow_id) AS flows
ORDER BY flows DESC, host
"""

TOP_SUBNETS_IN_WINDOW_REL = """
MATCH (sn:Subnet)<-[:BELONGS_TO]-(h:Host)<-[f:FLOWS_TO]-(:Host)
WHERE f.ts >= $since AND f.predicted <> 'benign' AND f.confidence >= $min_conf
RETURN sn.name AS subnet, count(DISTINCT h.ip) AS hosts,
       count(DISTINCT f.flow_id) AS flows, collect(DISTINCT f.class) AS classes
ORDER BY flows DESC, subnet
"""


def flow_queries(model: str | None = None):
    """Return the flow-query bundle for the selected reversible storage model."""
    if get_flow_model(model) == RELATIONSHIP:
        return SimpleNamespace(
            ACTIVE_TACTICS_IN_WINDOW=ACTIVE_TACTICS_IN_WINDOW_REL,
            ATTACK_TACTICS_IN_WINDOW=ATTACK_TACTICS_IN_WINDOW_REL,
            TOP_TARGETED_IN_WINDOW=TOP_TARGETED_IN_WINDOW_REL,
            TOP_SUBNETS_IN_WINDOW=TOP_SUBNETS_IN_WINDOW_REL,
        )
    return SimpleNamespace(
        ACTIVE_TACTICS_IN_WINDOW=ACTIVE_TACTICS_IN_WINDOW,
        ATTACK_TACTICS_IN_WINDOW=ATTACK_TACTICS_IN_WINDOW,
        TOP_TARGETED_IN_WINDOW=TOP_TARGETED_IN_WINDOW,
        TOP_SUBNETS_IN_WINDOW=TOP_SUBNETS_IN_WINDOW,
    )


#: Ordered class steps per session, grouped/counted in Python: Kuzu 0.11 cannot
#: collect per-hop values off a variable-length path, but single-hop works.
SESSION_STEPS = """
MATCH (s:Session)-[st:STEP]->(c:AttackClass)
RETURN s.id AS sid, st.step_idx AS idx, c.name AS attack
ORDER BY s.id, st.step_idx
"""

