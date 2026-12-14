#!/usr/bin/env python3
"""Zero-dependency Python AST pre-scanner for 12 ML silent engineering pitfalls (ML-A1..ML-D3).

Usage:
    python3 scripts/pre_scan.py <target_path> [--families A,B,C,D] [--format md|json] [--include-tests]
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_IGNORE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    ".mypy_cache",
    ".pytest_cache",
    "docs",
    "migrations",
}

EVAL_FUNC_RE = re.compile(
    r"^(eval|evaluate|validate|val_step|val_epoch|test_step|test_epoch|run_eval|compute_metrics)",
    re.IGNORECASE,
)

PREPROCESSOR_NAMES = {
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "Normalizer",
    "SimpleImputer",
    "KNNImputer",
    "PCA",
    "TruncatedSVD",
    "TfidfVectorizer",
    "CountVectorizer",
    "OneHotEncoder",
    "OrdinalEncoder",
    "LabelEncoder",
    "SelectKBest",
}

PREPROCESSOR_VAR_RE = re.compile(
    r"(scaler|imputer|pca|vectorizer|tfidf|encoder|selector|normalizer|preproc)",
    re.IGNORECASE,
)

GROUP_TIME_KEYS = {
    "patient_id",
    "subject_id",
    "user_id",
    "session_id",
    "group_id",
    "hospital_id",
    "site_id",
    "timestamp",
    "date",
    "datetime",
}

METRIC_VAR_RE = re.compile(
    r"(acc|accuracy|mean|avg|loss|score|f1|dice|auc|iou|metric|bleu|rouge|ppl)",
    re.IGNORECASE,
)

LOSS_FUNCS = {
    "mse_loss",
    "l1_loss",
    "smooth_l1_loss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "huber_loss",
}

OPTIMIZER_NAMES = {"Adam", "AdamW", "SGD", "RMSprop", "Adagrad", "Lion", "RAdam"}

HW_BACKEND_KEYWORDS = {
    "cuda",
    "flash_attn",
    "flash_attention",
    "autocast",
    "bfloat16",
    "bf16",
    "float16",
    "fp16",
    "compile",
    "triton",
    "xformers",
    "mps",
    "cudnn",
}

WARN_OR_RAISE_NAMES = {
    "warn",
    "warning",
    "error",
    "critical",
    "exception",
    "print",
    "fatal",
}

ACCUM_VAR_RE = re.compile(r"(accum|grad_accum|accumulation)", re.IGNORECASE)


@dataclass
class Finding:
    pitfall_id: str
    family: str
    file: str
    line: int
    title: str
    why_flagged: str
    snippet: str


def _get_call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _get_dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _get_dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _extract_snippet(lines: list[str], lineno: int, radius: int = 1) -> str:
    start = max(0, lineno - 1 - radius)
    end = min(len(lines), lineno + radius)
    return "\n".join(f"{i + 1}: {lines[i]}" for i in range(start, end))


def _node_has_call(node: ast.AST, names: set[str]) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and _get_call_name(child) in names:
            return True
    return False


def _node_contains_text(source_segment: str, keywords: Iterable[str]) -> bool:
    low = source_segment.lower()
    return any(k.lower() in low for k in keywords)


def _has_no_grad_context(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in func.decorator_list:
        dname = _get_dotted_name(dec.func if isinstance(dec, ast.Call) else dec)
        if any(k in dname for k in ("no_grad", "inference_mode")):
            return True
    for child in ast.walk(func):
        if isinstance(child, ast.With):
            for item in child.items:
                cname = _get_dotted_name(
                    item.context_expr.func
                    if isinstance(item.context_expr, ast.Call)
                    else item.context_expr
                )
                if any(k in cname for k in ("no_grad", "inference_mode")):
                    return True
    return False


def _scan_a1(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not EVAL_FUNC_RE.match(node.name):
            continue

        # Look for model forward calls like model(x), net(x), self.model(x)
        has_forward = False
        has_eval_call = False
        train_call_line: int | None = None
        # Skip nested `def train(...)` methods defined inside helper classes
        nested_train_calls: set[int] = set()
        for child in ast.walk(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child is not node and child.name == "train":
                for sub in ast.walk(child):
                    if isinstance(sub, ast.Call) and _get_call_name(sub) == "train":
                        nested_train_calls.add(sub.lineno)

        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                cname = _get_call_name(child)
                dotted = _get_dotted_name(child.func)
                if cname == "eval":
                    has_eval_call = True
                elif cname == "train" and child.lineno not in nested_train_calls:
                    # Ignore model.train(False)
                    if not (
                        child.args
                        and isinstance(child.args[0], ast.Constant)
                        and child.args[0].value is False
                    ):
                        train_call_line = child.lineno
                elif dotted in {"model", "net", "self.model", "self.net", "network"} or dotted.endswith(
                    (".model", ".net")
                ):
                    has_forward = True

        src = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
        if train_call_line is not None and "mc_dropout" not in src.lower() and "mc-dropout" not in src.lower():
            findings.append(
                Finding(
                    pitfall_id="ML-A1",
                    family="A",
                    file=path,
                    line=train_call_line,
                    title="model.train() called inside evaluation function",
                    why_flagged=f"Function `{node.name}` calls `.train()` during evaluation without MC-Dropout documentation.",
                    snippet=_extract_snippet(lines, train_call_line),
                )
            )
        elif has_forward and not has_eval_call and not _has_no_grad_context(node):
            findings.append(
                Finding(
                    pitfall_id="ML-A1",
                    family="A",
                    file=path,
                    line=node.lineno,
                    title="Evaluation function missing model.eval() and torch.no_grad()",
                    why_flagged=f"Function `{node.name}` runs a model forward pass without `.eval()` or `torch.no_grad()`/`inference_mode()`.",
                    snippet=_extract_snippet(lines, node.lineno),
                )
            )

    # Case 2: Inference/eval wrapper class loads from_pretrained() and runs generate/eval without .eval()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        cls_src = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
        if ".from_pretrained(" not in cls_src:
            continue
        if ".eval()" in cls_src or ".train(" in cls_src or ".backward(" in cls_src:
            continue
        has_infer_method = any(
            isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            and item.name in {"generate", "loglikelihood", "evaluate", "predict", "score"}
            for item in node.body
        )
        if not has_infer_method:
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and _get_call_name(child) == "from_pretrained":
                findings.append(
                    Finding(
                        pitfall_id="ML-A1",
                        family="A",
                        file=path,
                        line=child.lineno,
                        title="Pretrained model loaded in inference class without .eval()",
                        why_flagged=f"Class `{node.name}` loads a model via `from_pretrained()` for inference without calling `.eval()`.",
                        snippet=_extract_snippet(lines, child.lineno),
                    )
                )
                break
    return findings


def _scan_a2(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    full_src = "\n".join(lines)

    # Case 1: DistributedSampler on val/test without truncation/dedup
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if isinstance(node.value, ast.Call) and _get_call_name(node.value) == "DistributedSampler":
                targets_str = " ".join(_get_dotted_name(t) for t in node.targets).lower()
                args_str = ast.unparse(node.value).lower() if hasattr(ast, "unparse") else ""
                if any(k in targets_str or k in args_str for k in ("val", "test", "eval")):
                    if "drop_last=true" not in args_str and "len(" not in full_src.lower():
                        findings.append(
                            Finding(
                                pitfall_id="ML-A2",
                                family="A",
                                file=path,
                                line=node.lineno,
                                title="DistributedSampler used for val/test without deduplication",
                                why_flagged="DistributedSampler pads datasets to match world_size; without length truncation, padded duplicates distort val/test metrics.",
                                snippet=_extract_snippet(lines, node.lineno),
                            )
                        )

    # Case 2: all_reduce on a mean/metric divided by world_size without count reduction
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        func_src = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
        if "all_reduce" not in func_src:
            continue
        has_world_div = bool(re.search(r"/\s*(dist\.get_world_size\(\)|world_size)", func_src))
        has_count_reduce = bool(
            re.search(r"all_reduce\([^)]*(count|total|num_samples|n_samples|denom)", func_src, re.IGNORECASE)
        )
        if has_world_div and not has_count_reduce:
            for child in ast.walk(node):
                if isinstance(child, ast.Call) and _get_call_name(child) == "all_reduce":
                    arg_txt = ast.unparse(child.args[0]) if child.args and hasattr(ast, "unparse") else ""
                    if METRIC_VAR_RE.search(arg_txt):
                        findings.append(
                            Finding(
                                pitfall_id="ML-A2",
                                family="A",
                                file=path,
                                line=child.lineno,
                                title="Unweighted DDP all_reduce mean divided by world_size",
                                why_flagged=f"`all_reduce({arg_txt})` is divided by world_size without reducing sample counts; uneven shards distort the global average.",
                                snippet=_extract_snippet(lines, child.lineno),
                            )
                        )
                        break
    return findings


def _scan_a3(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    full_src = "\n".join(lines)
    has_unit_linear = bool(re.search(r"Linear\([^)]*,\s*1\s*\)", full_src))

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        func_src = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
        has_shape_guard = any(
            k in func_src
            for k in (".squeeze(", ".view_as(", ".reshape(", ".view(", ".shape ==", "shape !=", "assert ")
        )
        if has_shape_guard:
            continue

        for child in ast.walk(node):
            if isinstance(child, ast.Call) and _get_call_name(child) in LOSS_FUNCS:
                if has_unit_linear or re.search(r"\(\s*\w+\s*,\s*1\s*\)", func_src):
                    findings.append(
                        Finding(
                            pitfall_id="ML-A3",
                            family="A",
                            file=path,
                            line=child.lineno,
                            title="Potential silent shape broadcasting in elementwise loss/metric",
                            why_flagged=f"`{_get_call_name(child)}` is called without shape alignment (`.squeeze`/`.view_as`/`assert shape`) alongside a `(..., 1)` output.",
                            snippet=_extract_snippet(lines, child.lineno),
                        )
                    )
                    break
    return findings


def _scan_b1(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    scopes: list[list[ast.stmt]] = []
    if isinstance(tree, ast.Module):
        scopes.append(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append(node.body)

    for body in scopes:
        fit_lines: list[tuple[int, str]] = []
        split_lines: list[int] = []
        for stmt in body:
            for child in ast.walk(stmt):
                if not isinstance(child, ast.Call):
                    continue
                cname = _get_call_name(child)
                if cname in {"train_test_split", "KFold", "StratifiedKFold", "GroupKFold", "TimeSeriesSplit"}:
                    split_lines.append(child.lineno)
                elif cname in {"fit_transform", "fit"}:
                    owner = _get_dotted_name(child.func.value) if isinstance(child.func, ast.Attribute) else ""
                    if PREPROCESSOR_VAR_RE.search(owner) or any(p in owner for p in PREPROCESSOR_NAMES):
                        # Exclude fits explicitly on *_train
                        arg0 = ast.unparse(child.args[0]) if child.args and hasattr(ast, "unparse") else ""
                        if "train" not in arg0.lower():
                            fit_lines.append((child.lineno, f"{owner}.{cname}({arg0})"))
        if fit_lines and split_lines:
            first_split = min(split_lines)
            for fline, desc in fit_lines:
                if fline < first_split:
                    findings.append(
                        Finding(
                            pitfall_id="ML-B1",
                            family="B",
                            file=path,
                            line=fline,
                            title="Preprocessor fit/fit_transform called before train/test split",
                            why_flagged=f"`{desc}` runs on line {fline} before splitting on line {first_split}, leaking validation/test statistics.",
                            snippet=_extract_snippet(lines, fline),
                        )
                    )
    return findings


def _scan_b2(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    full_src = "\n".join(lines).lower()
    matched_keys = sorted(k for k in GROUP_TIME_KEYS if k in full_src)
    if not matched_keys:
        return findings

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        cname = _get_call_name(node)
        if cname == "train_test_split":
            shuffle_false = any(
                kw.arg == "shuffle"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is False
                for kw in node.keywords
            )
            if not shuffle_false:
                findings.append(
                    Finding(
                        pitfall_id="ML-B2",
                        family="B",
                        file=path,
                        line=node.lineno,
                        title="Random train_test_split used alongside group/time identifiers",
                        why_flagged=f"`train_test_split` with shuffling is used while file references group/time keys ({', '.join(matched_keys[:3])}).",
                        snippet=_extract_snippet(lines, node.lineno),
                    )
                )
        elif cname == "KFold":
            findings.append(
                Finding(
                    pitfall_id="ML-B2",
                    family="B",
                    file=path,
                    line=node.lineno,
                    title="Plain KFold used alongside group/time identifiers",
                    why_flagged=f"`KFold` is used while file references group/time keys ({', '.join(matched_keys[:3])}); consider GroupKFold or TimeSeriesSplit.",
                    snippet=_extract_snippet(lines, node.lineno),
                )
            )
    return findings


def _scan_b3(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    full_src = "\n".join(lines)
    uses_np_or_py_rng = bool(re.search(r"\b(np\.random|numpy\.random|random\.(random|randint|uniform|choice|gauss))", full_src))
    if not uses_np_or_py_rng:
        return findings

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _get_call_name(node) != "DataLoader":
            continue
        kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
        num_workers = kw_map.get("num_workers")
        has_worker_init = "worker_init_fn" in kw_map and not (
            isinstance(kw_map["worker_init_fn"], ast.Constant) and kw_map["worker_init_fn"].value is None
        )
        workers_gt_zero = False
        if isinstance(num_workers, ast.Constant) and isinstance(num_workers.value, int) and num_workers.value > 0:
            workers_gt_zero = True
        if workers_gt_zero and not has_worker_init:
            findings.append(
                Finding(
                    pitfall_id="ML-B3",
                    family="B",
                    file=path,
                    line=node.lineno,
                    title="DataLoader with num_workers > 0 missing worker_init_fn",
                    why_flagged="File uses NumPy/Python `random` alongside `DataLoader(num_workers > 0)` without `worker_init_fn`, risking identical augmentations across workers.",
                    snippet=_extract_snippet(lines, node.lineno),
                )
            )
    return findings


def _scan_c1(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try) or not node.handlers:
            continue
        try_src = "\n".join(lines[node.lineno - 1 : node.handlers[0].lineno - 1])
        is_hw_try = _node_contains_text(try_src, HW_BACKEND_KEYWORDS)
        is_weights_only_try = "weights_only=True" in try_src

        for handler in node.handlers:
            has_loud_signal = _node_has_call(handler, WARN_OR_RAISE_NAMES) or any(
                isinstance(n, ast.Raise) for n in ast.walk(handler)
            )
            if has_loud_signal:
                continue
            handler_src = "\n".join(
                lines[handler.lineno - 1 : getattr(handler, "end_lineno", handler.lineno)]
            )
            if is_hw_try:
                findings.append(
                    Finding(
                        pitfall_id="ML-C1",
                        family="C",
                        file=path,
                        line=handler.lineno,
                        title="Silent hardware/precision/backend fallback without warning",
                        why_flagged="Exception handler around CUDA/precision/kernel code silently falls back without logging a warning or raising.",
                        snippet=_extract_snippet(lines, handler.lineno),
                    )
                )
            elif is_weights_only_try and "weights_only=True" not in handler_src and "load" in handler_src:
                findings.append(
                    Finding(
                        pitfall_id="ML-C1",
                        family="C",
                        file=path,
                        line=handler.lineno,
                        title="Silent downgrade from weights_only=True loader without warning",
                        why_flagged="Exception handler silently retries checkpoint loading without `weights_only=True` and without warning or raising.",
                        snippet=_extract_snippet(lines, handler.lineno),
                    )
                )
            elif handler.type is None and any(
                isinstance(s, ast.Assign)
                and isinstance(s.value, ast.Constant)
                and s.value.value is False
                for s in handler.body
            ):
                findings.append(
                    Finding(
                        pitfall_id="ML-C1",
                        family="C",
                        file=path,
                        line=handler.lineno,
                        title="Bare except silently disables feature/kernel flag without warning",
                        why_flagged="Bare `except:` catches BaseException and silently disables a fast-path/feature flag without warning.",
                        snippet=_extract_snippet(lines, handler.lineno),
                    )
                )
    return findings


def _is_broad_except(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    tname = _get_dotted_name(handler.type)
    return tname in {"Exception", "BaseException"}


def _scan_c2(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    # Case 1: broad `except:` / `except Exception:` with bare continue/pass inside a for loop
    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.ExceptHandler) and _is_broad_except(child):
                if len(child.body) == 1 and isinstance(child.body[0], (ast.Continue, ast.Pass)):
                    findings.append(
                        Finding(
                            pitfall_id="ML-C2",
                            family="C",
                            file=path,
                            line=child.lineno,
                            title="Loop silently skips failed item via broad except/continue",
                            why_flagged="Broad exception inside loop is swallowed with `continue`/`pass` and no failure counter or warning, silently shrinking the denominator.",
                            snippet=_extract_snippet(lines, child.lineno),
                        )
                    )

    # Case 2: nan_to_num without isnan/isfinite tracking in same function
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        func_src = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
        if "nan_to_num" in func_src and not any(
            k in func_src for k in ("isnan", "isfinite", "warn", "warning", "num_nan", "nan_count")
        ):
            for child in ast.walk(node):
                if isinstance(child, ast.Call) and _get_call_name(child) == "nan_to_num":
                    findings.append(
                        Finding(
                            pitfall_id="ML-C2",
                            family="C",
                            file=path,
                            line=child.lineno,
                            title="nan_to_num silently masks NaN/Inf values without tracking",
                            why_flagged="`nan_to_num` replaces NaN/Inf without checking or logging how many values were affected.",
                            snippet=_extract_snippet(lines, child.lineno),
                        )
                    )
                    break
    return findings


def _scan_c3(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    full_src = "\n".join(lines)

    # Case 1: argparse flag never referenced after parsing in same file
    if "parse_args" in full_src:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _get_call_name(node) == "add_argument":
                # argparse stores under explicit `dest=` or the FIRST `--long-flag`
                dest_name: str | None = None
                for kw in node.keywords:
                    if kw.arg == "dest" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        dest_name = kw.value.value
                        break
                if dest_name is None:
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                            dest_name = arg.value.lstrip("-").replace("-", "_")
                            break
                flag_names = [dest_name] if dest_name else []
                for fname in flag_names:
                    # Look for attribute or key access anywhere else in file
                    attr_hits = len(re.findall(rf"\.{re.escape(fname)}\b", full_src))
                    key_hits = len(re.findall(rf"['\"]{re.escape(fname)}['\"]", full_src))
                    if attr_hits == 0 and key_hits == 0:
                        findings.append(
                            Finding(
                                pitfall_id="ML-C3",
                                family="C",
                                file=path,
                                line=node.lineno,
                                title=f"Dead CLI hyperparameter `--{fname}` never referenced",
                                why_flagged=f"Argument `{fname}` is registered via `add_argument` but never accessed via `.{fname}` or dict lookup in this file.",
                                snippet=_extract_snippet(lines, node.lineno),
                            )
                        )

    # Case 2: stub function returning constant with TODO/dummy marker
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body_no_doc = [
            s
            for s in node.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
        ]
        if len(body_no_doc) == 1 and isinstance(body_no_doc[0], ast.Return):
            ret = body_no_doc[0].value
            if isinstance(ret, ast.Constant) and isinstance(ret.value, (int, float)):
                func_src = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
                if any(k in func_src.lower() for k in ("todo", "fixme", "dummy", "placeholder", "stub")):
                    findings.append(
                        Finding(
                            pitfall_id="ML-C3",
                            family="C",
                            file=path,
                            line=node.lineno,
                            title=f"Placeholder stub `{node.name}` returns constant {ret.value}",
                            why_flagged="Active function marked TODO/dummy returns a hardcoded numeric constant.",
                            snippet=_extract_snippet(lines, node.lineno),
                        )
                    )
    return findings


def _scan_d1(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue
        loop_src = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
        if ".backward(" not in loop_src:
            continue
        accum_match = re.search(r"%\s*([a-zA-Z_][a-zA-Z0-9_]*)", loop_src)
        if not accum_match:
            continue
        accum_var = accum_match.group(1)
        if not ACCUM_VAR_RE.search(accum_var):
            continue

        # Check if loss is divided by accum_var before backward
        scaled = bool(re.search(rf"/\s*{re.escape(accum_var)}\b", loop_src))
        if not scaled:
            for child in ast.walk(node):
                if isinstance(child, ast.Call) and _get_call_name(child) == "backward":
                    findings.append(
                        Finding(
                            pitfall_id="ML-D1",
                            family="D",
                            file=path,
                            line=child.lineno,
                            title="Gradient accumulation backward() called on unscaled loss",
                            why_flagged=f"Loop accumulates gradients every `{accum_var}` steps, but `loss` is not divided by `{accum_var}` before `.backward()`.",
                            snippet=_extract_snippet(lines, child.lineno),
                        )
                    )
                    break

        # Check if scheduler.step() sits at top-level of loop while optimizer.step() is inside the % if-block
        opt_in_if = False
        sched_top_line: int | None = None
        for stmt in node.body:
            if isinstance(stmt, ast.If):
                if_src = "\n".join(lines[stmt.lineno - 1 : getattr(stmt, "end_lineno", stmt.lineno)])
                if accum_var in if_src and "step()" in if_src:
                    opt_in_if = True
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                dotted = _get_dotted_name(stmt.value.func)
                if dotted.endswith(".step") and "sched" in dotted.lower():
                    sched_top_line = stmt.lineno
        if opt_in_if and sched_top_line is not None:
            findings.append(
                Finding(
                    pitfall_id="ML-D1",
                    family="D",
                    file=path,
                    line=sched_top_line,
                    title="scheduler.step() called every micro-step during gradient accumulation",
                    why_flagged=f"`scheduler.step()` runs outside the `% {accum_var}` optimizer-step guard, advancing LR {accum_var}x too fast.",
                    snippet=_extract_snippet(lines, sched_top_line),
                )
            )

    # Case 2: HuggingFace Trainer subclass overrides compute_loss without setting model_accepts_loss_kwargs = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        base_names = {_get_dotted_name(b).split(".")[-1] for b in node.bases}
        if not (base_names & {"Trainer", "BaseTrainer", "_BaseTrainer"}):
            continue
        cls_src = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
        if "model_accepts_loss_kwargs" in cls_src:
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "compute_loss":
                if not item.body:
                    continue
                body_src = "\n".join(
                    lines[item.body[0].lineno - 1 : getattr(item, "end_lineno", item.lineno)]
                )
                if (
                    "super().compute_loss" not in body_src
                    and "num_items_in_batch" not in body_src
                    and "gradient_accumulation_steps" not in body_src
                ):
                    findings.append(
                        Finding(
                            pitfall_id="ML-D1",
                            family="D",
                            file=path,
                            line=item.lineno,
                            title="Trainer subclass overrides compute_loss without loss-scaling guard",
                            why_flagged=f"`{node.name}.compute_loss` computes a custom loss without setting `model_accepts_loss_kwargs = False` or handling `num_items_in_batch` / `gradient_accumulation_steps`.",
                            snippet=_extract_snippet(lines, item.lineno),
                        )
                    )
    return findings


def _scan_d2(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    scopes: list[list[ast.stmt]] = []
    if isinstance(tree, ast.Module):
        scopes.append(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append(node.body)

    for body in scopes:
        opt_line: int | None = None
        wrap_line: int | None = None
        has_add_param_group = False
        for stmt in body:
            stmt_src = "\n".join(lines[stmt.lineno - 1 : getattr(stmt, "end_lineno", stmt.lineno)])
            if "add_param_group" in stmt_src:
                has_add_param_group = True
            for child in ast.walk(stmt):
                if isinstance(child, ast.Call):
                    cname = _get_call_name(child)
                    if cname in OPTIMIZER_NAMES and opt_line is None:
                        opt_line = child.lineno
                    elif cname in {"get_peft_model", "inject_adapter_in_model"} and wrap_line is None:
                        wrap_line = child.lineno
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    tname = _get_dotted_name(tgt)
                    if re.search(r"\.(fc|head|classifier|lm_head)$", tname) and opt_line is not None:
                        wrap_line = stmt.lineno

        if opt_line is not None and wrap_line is not None and opt_line < wrap_line and not has_add_param_group:
            findings.append(
                Finding(
                    pitfall_id="ML-D2",
                    family="D",
                    file=path,
                    line=wrap_line,
                    title="Model head/adapter added after optimizer initialization",
                    why_flagged=f"Optimizer was created on line {opt_line} before adding/replacing parameters on line {wrap_line} without `add_param_group`.",
                    snippet=_extract_snippet(lines, wrap_line),
                )
            )

    # Case 2: loss = ...detach() before loss.backward()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        func_src = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
        if ".backward(" not in func_src:
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.Assign):
                t_names = {_get_dotted_name(t) for t in child.targets}
                if any("loss" in t for t in t_names):
                    val_src = ast.unparse(child.value) if hasattr(ast, "unparse") else ""
                    if ".detach(" in val_src or ".item(" in val_src:
                        findings.append(
                            Finding(
                                pitfall_id="ML-D2",
                                family="D",
                                file=path,
                                line=child.lineno,
                                title="Loss tensor detached before backward()",
                                why_flagged="Loss assignment calls `.detach()` or `.item()`, silently severing gradient flow.",
                                snippet=_extract_snippet(lines, child.lineno),
                            )
                        )
    return findings


def _scan_d3(tree: ast.AST, path: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []

    # Case 1: load_state_dict(..., strict=False) with ignored return value
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if _get_call_name(call) == "load_state_dict":
                strict_false = any(
                    kw.arg == "strict"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is False
                    for kw in call.keywords
                )
                if strict_false:
                    findings.append(
                        Finding(
                            pitfall_id="ML-D3",
                            family="D",
                            file=path,
                            line=call.lineno,
                            title="load_state_dict(strict=False) ignores missing/unexpected keys",
                            why_flagged="`load_state_dict(..., strict=False)` return value is discarded; mismatched checkpoint keys silently leave weights randomly initialized.",
                            snippet=_extract_snippet(lines, call.lineno),
                        )
                    )

    # Case 2: resume / load_checkpoint function skips optimizer/scheduler state
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not re.search(r"(resume|load_checkpoint|load_ckpt)", node.name, re.IGNORECASE):
            continue
        arg_names = {a.arg for a in node.args.args}
        func_src = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
        if "load_state_dict" not in func_src:
            continue
        missing_states = [
            name
            for name in ("optimizer", "scheduler", "lr_scheduler")
            if name in arg_names and f"{name}.load_state_dict" not in func_src
        ]
        if missing_states:
            findings.append(
                Finding(
                    pitfall_id="ML-D3",
                    family="D",
                    file=path,
                    line=node.lineno,
                    title=f"Resume function ignores {', '.join(missing_states)} state",
                    why_flagged=f"`{node.name}` accepts `{', '.join(missing_states)}` but never calls `.load_state_dict(...)` on it.",
                    snippet=_extract_snippet(lines, node.lineno),
                )
            )
    return findings


SCANNERS = {
    "A": (_scan_a1, _scan_a2, _scan_a3),
    "B": (_scan_b1, _scan_b2, _scan_b3),
    "C": (_scan_c1, _scan_c2, _scan_c3),
    "D": (_scan_d1, _scan_d2, _scan_d3),
}


def iter_python_files(target: Path, include_tests: bool = False) -> Iterable[Path]:
    if target.is_file():
        if target.suffix == ".py":
            yield target
        return
    for path in sorted(target.rglob("*.py")):
        parts = set(path.relative_to(target).parts)
        if parts & DEFAULT_IGNORE_DIRS:
            continue
        if not include_tests and any(p in {"tests", "test"} or p.startswith("test_") for p in parts):
            continue
        yield path


def scan_file(path: Path, families: set[str], root: Path | None = None) -> list[Finding]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError:
        return []

    lines = text.splitlines()
    rel = str(path.relative_to(root)) if root and path.is_relative_to(root) else str(path)
    results: list[Finding] = []
    seen: set[tuple[str, str, int]] = set()
    for fam in sorted(families):
        for fn in SCANNERS.get(fam, ()):
            for finding in fn(tree, rel, lines):
                key = (finding.pitfall_id, finding.file, finding.line)
                if key not in seen:
                    seen.add(key)
                    results.append(finding)
    return results


def scan_path(target: Path, families: set[str], include_tests: bool = False) -> list[Finding]:
    root = target if target.is_dir() else target.parent
    findings: list[Finding] = []
    for py_file in iter_python_files(target, include_tests=include_tests):
        findings.extend(scan_file(py_file, families=families, root=root))
    return findings


def format_markdown(findings: list[Finding], target: str) -> str:
    if not findings:
        return f"# Pre-Scan Report: `{target}`\n\nNo candidate pitfalls flagged.\n"
    out = [
        f"# Pre-Scan Report: `{target}`",
        "",
        f"Total candidate hotspots: **{len(findings)}** (all require `verify-and-repro` before marking `CONFIRMED`).",
        "",
        "| Pitfall ID | Location | Title |",
        "| --- | --- | --- |",
    ]
    for f in findings:
        out.append(f"| `{f.pitfall_id}` | `{f.file}:{f.line}` | {f.title} |")
    out.append("")
    for idx, f in enumerate(findings, 1):
        out.extend(
            [
                f"## {idx}. `{f.pitfall_id}` — {f.title}",
                f"- **Location**: `{f.file}:{f.line}`",
                f"- **Why flagged**: {f.why_flagged}",
                "```python",
                f.snippet,
                "```",
                "",
            ]
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-scan Python ML repositories for silent engineering pitfalls.")
    parser.add_argument("target", help="Path to a Python file or repository directory.")
    parser.add_argument(
        "--families",
        default="A,B,C,D",
        help="Comma-separated pitfall families to run (A,B,C,D). Default: A,B,C,D",
    )
    parser.add_argument(
        "--format",
        choices=("md", "json"),
        default="md",
        help="Output format (md or json). Default: md",
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="Include test files and tests/ directories in the scan.",
    )
    args = parser.parse_args(argv)

    target = Path(args.target)
    if not target.exists():
        print(f"Error: path does not exist: {target}", file=sys.stderr)
        return 2

    families = {f.strip().upper() for f in args.families.split(",") if f.strip()}
    invalid = families - set(SCANNERS)
    if invalid:
        print(f"Error: unknown family(ies): {', '.join(sorted(invalid))}", file=sys.stderr)
        return 2

    findings = scan_path(target, families=families, include_tests=args.include_tests)
    if args.format == "json":
        print(json.dumps([asdict(f) for f in findings], indent=2, ensure_ascii=False))
    else:
        print(format_markdown(findings, str(target)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
