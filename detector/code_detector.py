"""
Source Code AI Estimation Module (100% Local In-Memory Analysis)
Estimates likelihood of LLM-assisted code using local heuristics:
  1. Comment style & density
  2. Naming convention patterns & developer markers
  3. Syntactic nesting & indentation symmetry
  4. AST-based function length variance (for Python)
  5. Identifier token entropy
"""

import ast
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class CodeSignal:
    name: str
    ai_score: float
    weight: float
    label: str


@dataclass
class CodeResult:
    final_score: float
    verdict: str
    filename: str
    loc: int
    signals: list = field(default_factory=list)
    api_used: Optional[str] = None
    api_note: Optional[str] = None
    error: Optional[str] = None


_AI_COMMENT_PATTERNS = [
    r"//\s*(?:initialize|declare|define|import|set up|helper function)",
    r"#\s*(?:initialize|declare|define|import|set up|helper function)",
    r"/\*\*\s*\n\s*\*\s*(?:this function|method to|helper to)",
    r"#\s*Step\s*\d+:",
    r"//\s*Step\s*\d+:",
    r"#\s*Example usage:",
    r"//\s*Example usage:",
    r"#\s*Return the result",
    r"//\s*Return the result",
    r"#\s*Ensure that the input is valid",
    r"//\s*Ensure that the input is valid",
    r"#\s*This (function|method|class|variable|loop)",
    r"//\s*This (function|method|class|variable|loop)",
    r"#\s*Now we",
    r"//\s*Now we",
]

_AI_GENERIC_VARS = re.compile(
    r"\b(processed_data|result_list|temp_val|output_data|final_result|formatted_output"
    r"|data_list|item_list|new_list|response_data|api_response|error_message"
    r"|user_input|user_data|is_valid|is_success|is_found|my_function|my_class|my_variable)\b"
)

_HUMAN_MARKERS = re.compile(
    r"\b(TODO|FIXME|HACK|XXX|NOQA|WORKAROUND|kludge|wtf|idk|asdf|foobar"
    r"|console\.log|print\(f?['\"]here|print\(f?['\"]debug|breakpoint\(\)"
    r"|pdb\.set_trace|debugger;|tmp\d|test\d\d?|var\d\d?)\b",
    re.IGNORECASE
)


def analyze_comment_density_and_style(code: str) -> dict:
    lines = [l.strip() for l in code.split("\n") if l.strip()]
    if not lines:
        return {"ai_score": 0.5, "label": "Empty code file"}

    comment_lines = 0
    boilerplate_matches = 0

    for l in lines:
        if l.startswith(("#", "//", "/*", "*")):
            comment_lines += 1
            for pat in _AI_COMMENT_PATTERNS:
                if re.search(pat, l, re.IGNORECASE):
                    boilerplate_matches += 1
                    break  # count once per line

    ratio = comment_lines / len(lines)

    if boilerplate_matches >= 3:
        score = 0.92
        label = f"Self-narrating tutorial comment patterns ({boilerplate_matches} textbook AI markers)"
    elif ratio > 0.35 and boilerplate_matches >= 1:
        score = 0.75
        label = f"High comment ratio ({ratio:.1%}) with formal step-by-step annotation"
    elif ratio < 0.10:
        score = 0.20
        label = f"Minimal comments ({ratio:.1%}) — pragmatic engineer style"
    elif ratio < 0.20:
        score = 0.35
        label = f"Lean comment density ({ratio:.1%})"
    else:
        score = 0.50
        label = f"Balanced comment distribution ({ratio:.1%})"

    return {"ai_score": score, "label": label, "boilerplate_hits": boilerplate_matches}


def analyze_developer_idiosyncrasies(code: str) -> dict:
    """
    AI code lacks the human fingerprints of real development:
    TODOs, debug prints, temporary variable names, etc.
    """
    human_markers = len(_HUMAN_MARKERS.findall(code))
    ai_generic_vars = len(_AI_GENERIC_VARS.findall(code))

    if human_markers >= 3:
        score = 0.08
        label = f"Strong human development markers ({human_markers} pragmatism/debug artifacts)"
    elif human_markers >= 1:
        score = 0.25
        label = f"Human developer artifacts present ({human_markers} debug/todo markers)"
    elif ai_generic_vars >= 3:
        score = 0.90
        label = f"Dense AI-canonical generic naming ({ai_generic_vars} textbook variable names)"
    elif ai_generic_vars >= 1:
        score = 0.70
        label = f"Generic AI-style variable naming ({ai_generic_vars} textbook patterns)"
    else:
        score = 0.50
        label = "Neutral: no distinctive human or AI naming signals found"

    return {"ai_score": score, "label": label}


def analyze_indent_complexity(code: str) -> dict:
    """
    Measure indentation depth distribution.
    AI code tends to be more symmetrically structured.
    """
    indents = []
    for l in code.split("\n"):
        if l.strip():
            leading = len(l) - len(l.lstrip())
            indents.append(leading)

    if len(indents) < 5:
        return {"ai_score": 0.5, "label": "Brief code block"}

    indent_arr = np.array(indents, dtype=float)
    indent_std = float(indent_arr.std())
    # Distribution of unique indent levels — AI code uses fewer unique levels
    unique_levels = len(set(indents))
    depth_diversity = unique_levels / max(1, len(set(range(0, max(indents) + 1, 4))))

    if indent_std < 2.5 and unique_levels <= 3:
        score = 0.78
        label = f"Shallow symmetric nesting (std={indent_std:.1f}, {unique_levels} indent levels)"
    elif indent_std > 6.0 or unique_levels >= 6:
        score = 0.22
        label = f"Deep organic nesting complexity (std={indent_std:.1f}, {unique_levels} indent levels)"
    else:
        score = 0.48
        label = f"Moderate structural nesting (std={indent_std:.1f}, {unique_levels} levels)"

    return {"ai_score": score, "label": label}


def analyze_identifier_entropy(code: str) -> dict:
    """
    Measures diversity of identifier names.
    AI tools favor a narrow set of common English names.
    Diverse real codebases have project-specific identifiers.
    """
    # Extract identifier tokens (words in snake_case and camelCase)
    tokens = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b", code)
    if len(tokens) < 15:
        return {"ai_score": 0.5, "label": "Too few identifiers for entropy analysis"}

    counts = Counter(tokens)
    total = len(tokens)
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())
    max_entropy = math.log2(len(counts)) if len(counts) > 1 else 1.0
    rel_entropy = entropy / max_entropy if max_entropy > 0 else 0.5

    # Very high relative entropy = diverse identifiers = more likely human project code
    # Low relative entropy = repetitive generic names = likely AI
    if rel_entropy > 0.92:
        score = 0.18
        label = f"High identifier diversity (entropy={rel_entropy:.2f}) — project-specific naming"
    elif rel_entropy > 0.80:
        score = 0.40
        label = f"Good identifier variety (entropy={rel_entropy:.2f})"
    elif rel_entropy > 0.65:
        score = 0.62
        label = f"Moderate identifier repetition (entropy={rel_entropy:.2f})"
    else:
        score = 0.82
        label = f"Low identifier diversity (entropy={rel_entropy:.2f}) — repetitive AI naming"

    return {"ai_score": score, "label": label}


def analyze_function_length_variance(code: str) -> dict:
    """
    Uses Python AST where possible to measure function length distribution.
    AI-written functions tend to be uniformly medium-length.
    Falls back to regex for non-Python.
    """
    # Try Python AST
    try:
        tree = ast.parse(code)
        func_lines = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end = getattr(node, "end_lineno", None)
                if end:
                    func_lines.append(end - node.lineno + 1)
        if len(func_lines) >= 3:
            arr = np.array(func_lines, dtype=float)
            cv = float(arr.std() / (arr.mean() + 1e-6))
            if cv < 0.25:
                score = 0.80
                label = f"Uniform function lengths (CV={cv:.2f}) — typical AI scaffold pattern"
            elif cv < 0.55:
                score = 0.45
                label = f"Moderate function length variation (CV={cv:.2f})"
            else:
                score = 0.18
                label = f"High function length variance (CV={cv:.2f}) — organic real-world code"
            return {"ai_score": score, "label": label}
    except Exception:
        pass

    # Fallback regex for non-Python
    funcs = re.findall(
        r"(?:function\s+\w+|def\s+\w+|\w+\s*=\s*(?:async\s+)?(?:function|\(\w*\)\s*=>))[^{]*\{",
        code
    )
    if len(funcs) < 2:
        return {"ai_score": 0.5, "label": "Function structure not parseable (non-Python)"}
    return {"ai_score": 0.5, "label": f"{len(funcs)} function signatures detected (non-Python — structural check skipped)"}


def analyze_code(code: str, filename: str = "code.py") -> CodeResult:
    lines = [l for l in code.split("\n") if l.strip()]
    loc = len(lines)

    if loc < 5:
        return CodeResult(
            final_score=0.5,
            verdict="Insufficient Code",
            filename=filename,
            loc=loc,
            error="Code snippet too small (minimum 5 lines required for heuristic estimation)."
        )

    signals: list[CodeSignal] = []

    # 1. Comment density and boilerplate style
    comments = analyze_comment_density_and_style(code)
    signals.append(CodeSignal(
        name="Commentary & Boilerplate Style",
        ai_score=round(comments["ai_score"], 4),
        weight=3.0,
        label=comments["label"]
    ))

    # 2. Developer idiosyncrasies (TODOs, debug markers, naming)
    idioms = analyze_developer_idiosyncrasies(code)
    signals.append(CodeSignal(
        name="Developer Artifacts & Naming",
        ai_score=round(idioms["ai_score"], 4),
        weight=2.5,
        label=idioms["label"]
    ))

    # 3. Identifier entropy
    ident = analyze_identifier_entropy(code)
    signals.append(CodeSignal(
        name="Identifier Name Entropy",
        ai_score=round(ident["ai_score"], 4),
        weight=2.0,
        label=ident["label"]
    ))

    # 4. Function length variance (AST)
    func_var = analyze_function_length_variance(code)
    signals.append(CodeSignal(
        name="Function Length Variance (AST)",
        ai_score=round(func_var["ai_score"], 4),
        weight=1.5,
        label=func_var["label"]
    ))

    # 5. Indentation complexity
    indent = analyze_indent_complexity(code)
    signals.append(CodeSignal(
        name="Structural Nesting Complexity",
        ai_score=round(indent["ai_score"], 4),
        weight=1.5,
        label=indent["label"]
    ))

    total_w = sum(s.weight for s in signals)
    final_score = sum(s.ai_score * s.weight for s in signals) / total_w if total_w > 0 else 0.5

    verdict = (
        "Estimated Likely AI-Generated Code" if final_score >= 0.62
        else "Inconclusive / Mixed Signals" if final_score >= 0.38
        else "Estimated Likely Human-Written Code"
    )

    return CodeResult(
        final_score=round(final_score, 4),
        verdict=verdict,
        filename=filename,
        loc=loc,
        signals=signals,
    )
