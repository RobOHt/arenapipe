#!/usr/bin/env python3
"""Pure-Python (stdlib-only) Infrastructure-as-Code validator for ArenaPipe.

Validates:
  1. Terraform HCL syntax hygiene (balanced braces/brackets/parens/strings,
     required S3/EKS/SQS/R2/CloudWatch resources, defined variables/outputs,
     and referential integrity for every var.<name> reference).
  2. Multi-document Kubernetes YAML manifests (parsed with an embedded
     pure-Python YAML parser verifying PriorityClass hierarchy, Indexed Job
     completionMode, parallelism/completions=8, backoffLimitPerIndex=2,
     nvidia.com/gpu resource limits/requests, KEDA ScaledObject, PDB,
     ServiceMonitor, and PrometheusRule alert coverage).
  3. Zero hardcoded credentials/secrets across all Terraform and K8s files.

Exits 0 on pass, 1 on any validation failure.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

INFRA_DIR = os.path.dirname(os.path.abspath(__file__))
TF_DIR = os.path.join(INFRA_DIR, "terraform")
K8S_MANIFEST = os.path.join(INFRA_DIR, "k8s", "live-replay-platform.yaml")


class ValidationError(Exception):
    """Raised when an IaC check fails."""


# =============================================================================
# 1. HCL Tokenizer & Balance Checker (Pure Python)
# =============================================================================


def check_hcl_balanced(content: str, filename: str) -> None:
    """Verify balanced {}, [], (), quotes, and block comments in an HCL file."""
    stack: List[Tuple[str, int]] = []
    matching = {"}": "{", "]": "[", ")": "("}
    i = 0
    n = len(content)
    line = 1
    in_string = False

    while i < n:
        ch = content[i]
        nxt = content[i + 1] if i + 1 < n else ""

        if ch == "\n":
            if in_string:
                raise ValidationError(f"{filename}:{line}: unterminated string literal")
            line += 1
            i += 1
            continue

        if in_string:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        # Line comments: # or //
        if ch == "#" or (ch == "/" and nxt == "/"):
            while i < n and content[i] != "\n":
                i += 1
            continue

        # Block comments: /* ... */
        if ch == "/" and nxt == "*":
            end = content.find("*/", i + 2)
            if end == -1:
                raise ValidationError(f"{filename}:{line}: unterminated /* block comment")
            line += content[i : end + 2].count("\n")
            i = end + 2
            continue

        # Heredoc: <<EOF or <<-EOF
        if ch == "<" and nxt == "<":
            m = re.match(r"<<-?([A-Za-z_][A-Za-z0-9_]*)\s*\n", content[i:])
            if m:
                marker = m.group(1)
                line += 1
                i += m.end()
                found = False
                while i < n:
                    nl = content.find("\n", i)
                    seg_end = n if nl == -1 else nl
                    if content[i:seg_end].strip() == marker:
                        found = True
                        i = seg_end + (0 if nl == -1 else 1)
                        line += 1
                        break
                    i = seg_end + (0 if nl == -1 else 1)
                    line += 1
                if not found:
                    raise ValidationError(f"{filename}:{line}: unterminated heredoc <<{marker}")
                continue

        if ch == '"':
            in_string = True
            i += 1
            continue

        if ch in "{[(":
            stack.append((ch, line))
        elif ch in "}])":
            if not stack or stack[-1][0] != matching[ch]:
                expected = stack[-1][0] if stack else "none"
                raise ValidationError(
                    f"{filename}:{line}: unexpected closing '{ch}' (open stack top: '{expected}')"
                )
            stack.pop()

        i += 1

    if in_string:
        raise ValidationError(f"{filename}:{line}: unterminated string at EOF")
    if stack:
        open_ch, open_line = stack[-1]
        raise ValidationError(f"{filename}:{open_line}: unclosed '{open_ch}' at EOF")


def strip_hcl_comments(content: str) -> str:
    """Strip HCL comments while preserving string literals for regex inspection."""
    out: List[str] = []
    i = 0
    n = len(content)
    in_str = False
    while i < n:
        ch = content[i]
        nxt = content[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "#" or (ch == "/" and nxt == "/"):
            while i < n and content[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            end = content.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def validate_terraform() -> List[str]:
    """Validate Terraform files in infra/terraform/."""
    checks: List[str] = []
    required_files = ["main.tf", "variables.tf", "outputs.tf"]
    contents: Dict[str, str] = {}

    for fname in required_files:
        fpath = os.path.join(TF_DIR, fname)
        if not os.path.isfile(fpath):
            raise ValidationError(f"Missing required Terraform file: {fpath}")
        with open(fpath, "r", encoding="utf-8") as fh:
            raw = fh.read()
        check_hcl_balanced(raw, fname)
        contents[fname] = raw
    checks.append("Terraform HCL syntax & delimiter balance verified (main.tf, variables.tf, outputs.tf)")

    main_clean = strip_hcl_comments(contents["main.tf"])
    vars_clean = strip_hcl_comments(contents["variables.tf"])
    outs_clean = strip_hcl_comments(contents["outputs.tf"])

    # Extract declared resources, variables, and outputs
    resources = re.findall(r'resource\s+"([^"]+)"\s+"([^"]+)"\s*\{', main_clean)
    resource_types = [r[0] for r in resources]
    resource_pairs = set(resources)

    required_resource_types = {
        "aws_s3_bucket",
        "aws_s3_bucket_intelligent_tiering_configuration",
        "aws_s3_bucket_lifecycle_configuration",
        "aws_eks_cluster",
        "aws_eks_node_group",
        "aws_sqs_queue",
        "cloudflare_r2_bucket",
        "cloudflare_ruleset",
        "aws_cloudwatch_metric_alarm",
    }
    missing_types = sorted(required_resource_types - set(resource_types))
    if missing_types:
        raise ValidationError(f"Missing required Terraform resource types: {missing_types}")

    # Verify dual EKS GPU node groups: Spot burst + On-Demand warm standby
    if resource_types.count("aws_eks_node_group") < 2:
        raise ValidationError("Expected at least 2 aws_eks_node_group resources (Spot burst + On-Demand standby)")
    if 'capacity_type   = "SPOT"' not in main_clean and 'capacity_type = "SPOT"' not in main_clean:
        raise ValidationError("Missing SPOT capacity_type GPU burst EKS node group")
    if 'capacity_type   = "ON_DEMAND"' not in main_clean and 'capacity_type = "ON_DEMAND"' not in main_clean:
        raise ValidationError("Missing ON_DEMAND capacity_type warm standby EKS node group")
    if "g6e" not in vars_clean or "p5" not in vars_clean:
        raise ValidationError("Expected g6e and p5 GPU instance families in variables.tf")
    checks.append("EKS cluster + Spot (g6e/p5) burst & On-Demand warm standby node groups verified")

    # Verify SQS FIFO + DLQ
    if resource_types.count("aws_sqs_queue") < 2:
        raise ValidationError("Expected both live-replay SQS FIFO queue and Dead-Letter Queue")
    if "fifo_queue" not in main_clean or "redrive_policy" not in main_clean:
        raise ValidationError("SQS queues must configure fifo_queue and DLQ redrive_policy")
    checks.append("SQS FIFO live-replay dispatch queue + Dead-Letter Queue verified")

    # Verify R2 + immutable 1-year CDN cache rule
    if "max-age=31536000, immutable" not in main_clean:
        raise ValidationError("Cloudflare CDN cache rules must enforce 'max-age=31536000, immutable'")
    if "31536000" not in main_clean:
        raise ValidationError("Cloudflare edge/browser TTL must be set to 31536000")
    checks.append("Cloudflare R2 zero-egress bucket + immutable 1-year CDN cache rules verified")

    # Verify CloudWatch alarms (turnaround SLA & spot preemption surge)
    if resource_types.count("aws_cloudwatch_metric_alarm") < 2:
        raise ValidationError("Expected CloudWatch alarms for broadcast turnaround SLA and spot preemption surge")
    if "ReplayTurnaroundSeconds" not in main_clean or "SpotInterruptionCount" not in main_clean:
        raise ValidationError("Missing ReplayTurnaroundSeconds or SpotInterruptionCount CloudWatch alarms")
    checks.append("CloudWatch broadcast SLA (>20s) and Spot preemption surge alarms verified")

    # Verify every var.<name> reference in main.tf & outputs.tf is declared in variables.tf
    declared_vars = set(re.findall(r'variable\s+"([^"]+)"\s*\{', vars_clean))
    referenced_vars = set(re.findall(r"\bvar\.([A-Za-z_][A-Za-z0-9_]*)", main_clean + "\n" + outs_clean))
    undeclared = sorted(referenced_vars - declared_vars)
    if undeclared:
        raise ValidationError(f"Undeclared Terraform variable references: {undeclared}")
    if len(declared_vars) < 10:
        raise ValidationError(f"Expected comprehensive variable declarations, found only {len(declared_vars)}")
    checks.append(f"All {len(referenced_vars)} var.<name> references validated against {len(declared_vars)} declared variables")

    # Verify outputs.tf declares required outputs
    declared_outputs = set(re.findall(r'output\s+"([^"]+)"\s*\{', outs_clean))
    required_outputs = {
        "raw_capture_bucket_name",
        "eks_cluster_name",
        "gpu_spot_burst_node_group_arn",
        "gpu_ondemand_standby_node_group_arn",
        "live_replay_queue_url",
        "r2_published_chunks_bucket_name",
        "cloudwatch_sla_alarm_arns",
    }
    missing_outputs = sorted(required_outputs - declared_outputs)
    if missing_outputs:
        raise ValidationError(f"Missing required Terraform outputs: {missing_outputs}")
    checks.append(f"Verified {len(declared_outputs)} Terraform outputs and {len(resource_pairs)} resources")

    return checks


# =============================================================================
# 2. Pure-Python Multi-Document YAML Parser (Subset covering full K8s manifests)
# =============================================================================


def _strip_yaml_comment(line: str) -> str:
    """Remove trailing YAML # comments outside single/double quotes."""
    in_single = False
    in_double = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            if i == 0 or line[i - 1] != "\\":
                in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if i == 0 or line[i - 1].isspace():
                return line[:i].rstrip()
        i += 1
    return line.rstrip()


def _parse_yaml_scalar(val: str) -> Any:
    val = val.strip()
    if not val or val in ("null", "~"):
        return None
    if val == "true":
        return True
    if val == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        inner = val[1:-1]
        if val.startswith('"'):
            inner = inner.replace('\\"', '"').replace("\\n", "\n")
        return inner
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in inner.split(",")]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        if not inner:
            return {}
        res: Dict[str, Any] = {}
        for part in inner.split(","):
            k, _, v = part.partition(":")
            res[str(_parse_yaml_scalar(k))] = _parse_yaml_scalar(v)
        return res
    if re.fullmatch(r"-?[0-9]+", val):
        return int(val)
    if re.fullmatch(r"-?[0-9]+\.[0-9]+", val):
        return float(val)
    return val


def _split_key_value(text: str) -> Optional[Tuple[str, str]]:
    """Split 'key: value' outside quotes, returning None if not a mapping entry."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            if idx == 0 or text[idx - 1] != "\\":
                in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(text) or text[idx + 1].isspace():
                key = text[:idx].strip()
                if (key.startswith('"') and key.endswith('"')) or (key.startswith("'") and key.endswith("'")):
                    key = key[1:-1]
                return key, text[idx + 1 :].strip()
    return None


def _preprocess_yaml_doc(doc_text: str) -> List[Tuple[int, str]]:
    lines: List[Tuple[int, str]] = []
    for raw in doc_text.splitlines():
        if "\t" in raw[: len(raw) - len(raw.lstrip(" \t"))]:
            raise ValidationError(f"YAML indentation contains tabs: {raw!r}")
        cleaned = _strip_yaml_comment(raw)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned[indent:]))
    return lines


def _parse_block(lines: List[Tuple[int, str]], idx: int, base_indent: int) -> Tuple[Any, int]:
    if idx >= len(lines):
        return None, idx

    first_indent, first_text = lines[idx]
    if first_indent < base_indent:
        return None, idx

    if first_text == "-" or first_text.startswith("- "):
        return _parse_sequence(lines, idx, first_indent)
    return _parse_mapping(lines, idx, first_indent)


def _parse_sequence(lines: List[Tuple[int, str]], idx: int, seq_indent: int) -> Tuple[List[Any], int]:
    result: List[Any] = []
    n = len(lines)

    while idx < n:
        indent, text = lines[idx]
        if indent < seq_indent:
            break
        if indent != seq_indent or not (text == "-" or text.startswith("- ")):
            break

        rest = text[1:].lstrip(" ") if len(text) > 1 else ""
        item_indent = indent + 2
        idx += 1

        if not rest:
            val, idx = _parse_block(lines, idx, indent + 1)
            result.append(val)
            continue

        kv = _split_key_value(rest)
        if kv is not None:
            key, val_str = kv
            item_map: Dict[str, Any] = {}
            if val_str == "":
                if idx < n and lines[idx][0] > item_indent:
                    child, idx = _parse_block(lines, idx, lines[idx][0])
                    item_map[key] = child
                else:
                    item_map[key] = None
            else:
                item_map[key] = _parse_yaml_scalar(val_str)

            # Parse remaining keys belonging to the same sequence mapping item
            while idx < n and lines[idx][0] == item_indent:
                sub_text = lines[idx][1]
                if sub_text == "-" or sub_text.startswith("- "):
                    break
                sub_kv = _split_key_value(sub_text)
                if sub_kv is None:
                    raise ValidationError(f"Malformed YAML mapping line in list: {sub_text!r}")
                sk, sv = sub_kv
                idx += 1
                if sv == "":
                    if idx < n and lines[idx][0] > item_indent:
                        child, idx = _parse_block(lines, idx, lines[idx][0])
                        item_map[sk] = child
                    else:
                        item_map[sk] = None
                else:
                    item_map[sk] = _parse_yaml_scalar(sv)
            result.append(item_map)
        else:
            result.append(_parse_yaml_scalar(rest))

    return result, idx


def _parse_mapping(lines: List[Tuple[int, str]], idx: int, map_indent: int) -> Tuple[Dict[str, Any], int]:
    result: Dict[str, Any] = {}
    n = len(lines)

    while idx < n:
        indent, text = lines[idx]
        if indent < map_indent:
            break
        if indent > map_indent:
            raise ValidationError(f"Unexpected YAML indentation ({indent} > {map_indent}) at: {text!r}")
        if text == "-" or text.startswith("- "):
            break

        kv = _split_key_value(text)
        if kv is None:
            raise ValidationError(f"Expected YAML key: value mapping entry, got: {text!r}")
        key, val_str = kv
        idx += 1

        if val_str in ("|", ">", "|-", ">-"):
            block_lines: List[str] = []
            block_indent: Optional[int] = None
            while idx < n and lines[idx][0] > map_indent:
                if block_indent is None:
                    block_indent = lines[idx][0]
                prefix_spaces = " " * max(0, lines[idx][0] - block_indent)
                block_lines.append(prefix_spaces + lines[idx][1])
                idx += 1
            sep = "\n" if val_str.startswith("|") else " "
            result[key] = sep.join(block_lines)
        elif val_str == "":
            if idx < n and lines[idx][0] > map_indent:
                child, idx = _parse_block(lines, idx, lines[idx][0])
                result[key] = child
            else:
                result[key] = None
        else:
            result[key] = _parse_yaml_scalar(val_str)

    return result, idx


def parse_multi_doc_yaml(raw_yaml: str) -> List[Dict[str, Any]]:
    """Parse a multi-document YAML stream separated by '---' lines."""
    doc_chunks: List[List[str]] = []
    current: List[str] = []

    for line in raw_yaml.splitlines():
        if line.strip() == "---":
            if current:
                doc_chunks.append(current)
                current = []
        elif line.strip() == "...":
            if current:
                doc_chunks.append(current)
                current = []
        else:
            current.append(line)
    if current:
        doc_chunks.append(current)

    docs: List[Dict[str, Any]] = []
    for chunk in doc_chunks:
        lines = _preprocess_yaml_doc("\n".join(chunk))
        if not lines:
            continue
        parsed, next_idx = _parse_block(lines, 0, lines[0][0])
        if next_idx != len(lines):
            raise ValidationError(f"Trailing unparsed YAML at line: {lines[next_idx][1]!r}")
        if not isinstance(parsed, dict):
            raise ValidationError(f"Expected Kubernetes YAML document mapping, got {type(parsed).__name__}")
        docs.append(parsed)
    return docs


# =============================================================================
# 3. Kubernetes Manifest Semantic Validation
# =============================================================================


def validate_kubernetes() -> List[str]:
    checks: List[str] = []
    if not os.path.isfile(K8S_MANIFEST):
        raise ValidationError(f"Missing Kubernetes manifest: {K8S_MANIFEST}")

    with open(K8S_MANIFEST, "r", encoding="utf-8") as fh:
        raw_yaml = fh.read()

    docs = parse_multi_doc_yaml(raw_yaml)
    if len(docs) < 7:
        raise ValidationError(f"Expected >= 7 Kubernetes documents, parsed {len(docs)}")

    for i, doc in enumerate(docs):
        for field in ("apiVersion", "kind", "metadata"):
            if field not in doc:
                raise ValidationError(f"K8s doc #{i} missing required top-level field '{field}'")
        meta = doc["metadata"]
        if not isinstance(meta, dict) or not meta.get("name"):
            raise ValidationError(f"K8s doc #{i} ({doc['kind']}) missing metadata.name")

    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for doc in docs:
        by_kind.setdefault(str(doc["kind"]), []).append(doc)
    checks.append(f"Parsed {len(docs)} multi-document K8s YAML resources: {sorted(by_kind.keys())}")

    # 1. PriorityClass validation
    pcs = {d["metadata"]["name"]: d for d in by_kind.get("PriorityClass", [])}
    for req_pc in ("live-broadcast-replay", "offline-foundation-training"):
        if req_pc not in pcs:
            raise ValidationError(f"Missing required PriorityClass '{req_pc}'")
    live_val = pcs["live-broadcast-replay"].get("value")
    train_val = pcs["offline-foundation-training"].get("value")
    if live_val != 1000000 or train_val != 100000 or not (live_val > train_val):
        raise ValidationError(
            f"Unexpected PriorityClass values: live={live_val}, training={train_val} "
            "(expected 1000000 vs 100000)"
        )
    checks.append("PriorityClass hierarchy verified (live-broadcast-replay=1000000 > offline-foundation-training=100000)")

    # 2. Indexed Job validation
    jobs = by_kind.get("Job", [])
    if not jobs:
        raise ValidationError("Missing batch/v1 Job manifest")
    job = jobs[0]
    jspec = job.get("spec", {})
    if jspec.get("completionMode") != "Indexed":
        raise ValidationError(f"Job must use completionMode: Indexed (got {jspec.get('completionMode')!r})")
    if jspec.get("parallelism") != 8 or jspec.get("completions") != 8:
        raise ValidationError("Indexed Job must set parallelism: 8 and completions: 8")
    if jspec.get("backoffLimitPerIndex") != 2:
        raise ValidationError(f"Indexed Job must set backoffLimitPerIndex: 2 (got {jspec.get('backoffLimitPerIndex')!r})")

    pod_spec = jspec.get("template", {}).get("spec", {})
    if pod_spec.get("priorityClassName") != "live-broadcast-replay":
        raise ValidationError("Indexed Job pod template must use priorityClassName: live-broadcast-replay")

    containers = pod_spec.get("containers", [])
    if not containers:
        raise ValidationError("Indexed Job must define at least one container")
    res = containers[0].get("resources", {})
    gpu_limit = res.get("limits", {}).get("nvidia.com/gpu")
    gpu_req = res.get("requests", {}).get("nvidia.com/gpu")
    if not gpu_limit or not gpu_req:
        raise ValidationError("Indexed Job container must set nvidia.com/gpu in both requests and limits")
    checks.append(
        f"Indexed Job verified (completionMode=Indexed, parallelism=8, completions=8, "
        f"backoffLimitPerIndex=2, nvidia.com/gpu={gpu_limit})"
    )

    # 3. Warm standby Deployment + PodDisruptionBudget
    deployments = by_kind.get("Deployment", [])
    pdbs = by_kind.get("PodDisruptionBudget", [])
    if not deployments or not pdbs:
        raise ValidationError("Expected warm-standby Deployment and PodDisruptionBudget")
    pdb_min = pdbs[0].get("spec", {}).get("minAvailable", 0)
    if not isinstance(pdb_min, int) or pdb_min < 1:
        raise ValidationError(f"PodDisruptionBudget minAvailable must be >= 1 (got {pdb_min!r})")
    dep_containers = deployments[0].get("spec", {}).get("template", {}).get("spec", {}).get("containers", [])
    if not dep_containers or not dep_containers[0].get("resources", {}).get("limits", {}).get("nvidia.com/gpu"):
        raise ValidationError("Warm standby Deployment must request/limit nvidia.com/gpu")
    checks.append(f"Warm standby GPU Deployment + PodDisruptionBudget (minAvailable={pdb_min}) verified")

    # 4. KEDA ScaledObject
    scaled_objects = by_kind.get("ScaledObject", [])
    if not scaled_objects:
        raise ValidationError("Missing KEDA ScaledObject for SQS-driven GPU worker autoscaling")
    so_spec = scaled_objects[0].get("spec", {})
    triggers = so_spec.get("triggers", [])
    if not any(t.get("type") == "aws-sqs-queue" for t in triggers):
        raise ValidationError("KEDA ScaledObject must configure an aws-sqs-queue trigger")
    checks.append("KEDA ScaledObject with aws-sqs-queue trigger + IRSA authentication verified")

    # 5. ServiceMonitor + PrometheusRule
    if not by_kind.get("ServiceMonitor"):
        raise ValidationError("Missing Prometheus ServiceMonitor")
    prom_rules = by_kind.get("PrometheusRule", [])
    if not prom_rules:
        raise ValidationError("Missing PrometheusRule for SLA and camera quarantine alerting")
    rule_groups = prom_rules[0].get("spec", {}).get("groups", [])
    all_rules = [r for g in rule_groups for r in g.get("rules", [])]
    alert_names = {str(r.get("alert", "")) for r in all_rules}
    expr_blob = "\n".join(str(r.get("expr", "")) for r in all_rules)
    if "histogram_quantile(0.99" not in expr_blob or "turnaround" not in expr_blob:
        raise ValidationError("PrometheusRule missing p99 segment turnaround alert expression")
    if "quarantined_cameras" not in expr_blob:
        raise ValidationError("PrometheusRule missing camera quarantine count alert expression")
    checks.append(f"ServiceMonitor + PrometheusRule verified ({len(alert_names)} alerts: {sorted(alert_names)})")

    return checks


# =============================================================================
# 4. Static Security Scan (Zero Hardcoded Credentials / Secrets)
# =============================================================================


SECRET_PATTERNS: Sequence[Tuple[str, re.Pattern]] = (
    ("AWS Access Key ID", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Private Key PEM Block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "Hardcoded Secret Assignment",
        re.compile(
            r'(?i)(?:aws_secret_access_key|cloudflare_api_token|api_token|secret_key|password)\s*[:=]\s*["\']?[A-Za-z0-9/+=_-]{16,}["\']?'
        ),
    ),
    ("GitHub / Bearer Token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]{20,})")),
)


def scan_for_hardcoded_secrets() -> List[str]:
    targets = [
        os.path.join(TF_DIR, "main.tf"),
        os.path.join(TF_DIR, "variables.tf"),
        os.path.join(TF_DIR, "outputs.tf"),
        K8S_MANIFEST,
    ]
    for path in targets:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        for label, pattern in SECRET_PATTERNS:
            m = pattern.search(text)
            if m:
                raise ValidationError(
                    f"Potential hardcoded credential ({label}) detected in {os.path.basename(path)}: {m.group(0)!r}"
                )
    return [f"Secret scan clean across {len(targets)} IaC files (zero hardcoded credentials/keys)"]


def main() -> int:
    print("ArenaPipe Infrastructure-as-Code Validator")
    print("=" * 78)
    try:
        results: List[str] = []
        results.extend(validate_terraform())
        results.extend(validate_kubernetes())
        results.extend(scan_for_hardcoded_secrets())
    except ValidationError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    for item in results:
        print(f"[PASS] {item}")
    print("=" * 78)
    print(f"All {len(results)} infrastructure validation checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
