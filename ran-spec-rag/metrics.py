"""Scoring and statistics helpers, shared by evaluate.py and compare.py (v3)."""
import math
import random
import re


# ---------- Keyword matching (used to score hand-written questions) ----------

def normalise(text: str) -> str:
    return text.replace("\u00a0", " ").replace("\u2011", "-").replace("\u2010", "-")


def has_term(text: str, term: str) -> bool:
    """Whole-word match. Short all-caps acronyms (AM, MAC) are case-sensitive,
    so 'AM' does not match the word 'am'. A plural 's' is allowed (gNB -> gNBs)."""
    flags = 0 if (term.isupper() and len(term) <= 5) else re.IGNORECASE
    pattern = r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?:s|es)?(?![A-Za-z0-9])"
    return re.search(pattern, normalise(text), flags) is not None


def group_matches(text: str, group) -> bool:
    """A group is one word, or a list of words where any one is enough."""
    options = [group] if isinstance(group, str) else group
    return any(has_term(text, option) for option in options)


def has_all(text: str, groups: list) -> bool:
    """True if every group is found (stops at the first missing one, so it is fast)."""
    return all(group_matches(text, g) for g in groups)


def keyword_coverage(text: str, groups: list) -> float:
    """Share of the groups found in the text (1.0 = all found)."""
    if not groups:
        return 1.0
    return sum(group_matches(text, g) for g in groups) / len(groups)


# ---------- Statistics ----------

def mean(values: list) -> float:
    return sum(values) / len(values) if values else float("nan")


def bootstrap_ci(values: list, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% confidence interval of a mean (e.g. Hit@k), by bootstrapping:
    draw the same number of questions again *with replacement*, many times, and see
    how much the mean moves. The middle 95% of those means is the interval."""
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Exact McNemar test (two-sided) for two methods tested on the same questions.
    Only the questions where they disagree count: if both methods were equally good,
    each disagreement would go to A or B like a fair coin flip. The p-value is the
    chance of a split at least this uneven under that assumption."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(p_values: list[float]) -> list[float]:
    """Holm correction: testing many pairs at once makes a 'lucky' p < 0.05 more likely,
    so the smallest p-value is multiplied by m, the next by m-1, and so on."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
