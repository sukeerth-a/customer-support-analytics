"""
Customer Support Ticket Analytics System
=========================================
Modules:
  1. Text Analytics & NLP
  2. Ticket Classification
  3. Response Time Analytics
  4. Support Performance Dashboard (CLI)
"""

import random
import re
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from typing import List, Dict, Tuple

# ─────────────────────────────────────────────
# SAMPLE DATA GENERATION
# ─────────────────────────────────────────────

CATEGORIES = ["Billing", "Technical", "Account", "Shipping", "General"]

SAMPLE_TICKETS = [
    {"id": 1,  "text": "I was charged twice for my subscription last month. Please refund the extra amount.",
     "category": "Billing",  "created": "2024-06-01 09:00", "resolved": "2024-06-01 10:30", "agent": "Alice"},
    {"id": 2,  "text": "My app keeps crashing whenever I try to upload a file. This is very frustrating.",
     "category": "Technical","created": "2024-06-01 09:15", "resolved": "2024-06-01 14:00", "agent": "Bob"},
    {"id": 3,  "text": "I forgot my password and the reset email never arrived.",
     "category": "Account",  "created": "2024-06-01 10:00", "resolved": "2024-06-01 10:45", "agent": "Alice"},
    {"id": 4,  "text": "Where is my order? It has been 10 days and I haven't received it.",
     "category": "Shipping", "created": "2024-06-02 08:30", "resolved": "2024-06-02 11:00", "agent": "Charlie"},
    {"id": 5,  "text": "How do I upgrade my plan to the premium tier?",
     "category": "Billing",  "created": "2024-06-02 09:00", "resolved": "2024-06-02 09:20", "agent": "Bob"},
    {"id": 6,  "text": "The login page shows an error 500 every time I try to sign in.",
     "category": "Technical","created": "2024-06-02 11:00", "resolved": "2024-06-03 09:00", "agent": "Alice"},
    {"id": 7,  "text": "I need to change the email address on my account.",
     "category": "Account",  "created": "2024-06-03 10:00", "resolved": "2024-06-03 10:30", "agent": "Charlie"},
    {"id": 8,  "text": "You sent me the wrong item. I ordered a blue shirt but received a red one.",
     "category": "Shipping", "created": "2024-06-03 13:00", "resolved": "2024-06-04 10:00", "agent": "Bob"},
    {"id": 9,  "text": "My invoice has incorrect tax information. Please correct it.",
     "category": "Billing",  "created": "2024-06-04 09:00", "resolved": "2024-06-04 12:00", "agent": "Alice"},
    {"id": 10, "text": "The export to CSV feature doesn't work in Firefox.",
     "category": "Technical","created": "2024-06-04 14:00", "resolved": "2024-06-05 09:30", "agent": "Charlie"},
    {"id": 11, "text": "I want to cancel my account and request a full refund.",
     "category": "Account",  "created": "2024-06-05 10:00", "resolved": "2024-06-05 11:00", "agent": "Bob"},
    {"id": 12, "text": "My package was marked delivered but I never received it.",
     "category": "Shipping", "created": "2024-06-05 09:00", "resolved": "2024-06-06 10:00", "agent": "Alice"},
    {"id": 13, "text": "How do I add a new payment method to my account?",
     "category": "General",  "created": "2024-06-06 08:00", "resolved": "2024-06-06 08:30", "agent": "Charlie"},
    {"id": 14, "text": "The mobile app is very slow on my Android device.",
     "category": "Technical","created": "2024-06-06 10:00", "resolved": "2024-06-06 15:00", "agent": "Bob"},
    {"id": 15, "text": "I am being billed even though I cancelled my subscription.",
     "category": "Billing",  "created": "2024-06-07 09:00", "resolved": "2024-06-07 11:30", "agent": "Alice"},
]


# ─────────────────────────────────────────────
# MODULE 1 — TEXT ANALYTICS & NLP
# ─────────────────────────────────────────────

STOPWORDS = {
    "i", "my", "me", "the", "a", "an", "is", "it", "to", "and", "for",
    "in", "on", "of", "do", "not", "but", "you", "we", "this", "that",
    "was", "are", "at", "be", "has", "have", "had", "how", "with", "can",
    "please", "very", "never", "even", "every", "time", "keep", "try",
    "i'm", "its", "by", "from", "been", "what", "when", "where", "also",
}

def tokenize(text: str) -> List[str]:
    """Lowercase, strip punctuation, split into tokens."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return [w for w in text.split() if w and w not in STOPWORDS and len(w) > 2]


def get_top_keywords(tickets: List[Dict], top_n: int = 10) -> List[Tuple[str, int]]:
    """Return the most frequent keywords across all ticket texts."""
    all_words: List[str] = []
    for t in tickets:
        all_words.extend(tokenize(t["text"]))
    return Counter(all_words).most_common(top_n)


def get_sentiment(text: str) -> str:
    """
    Rule-based sentiment: checks for negative / positive / neutral keyword sets.
    Returns 'Negative', 'Positive', or 'Neutral'.
    """
    negative_words = {
        "frustrated", "frustrating", "crash", "crashing", "wrong", "error",
        "never", "incorrect", "slow", "problem", "issue", "fail", "broken",
        "twice", "cancel", "charged", "overcharged",
    }
    positive_words = {
        "upgrade", "premium", "add", "change", "how", "request", "help",
    }
    tokens = set(tokenize(text))
    neg_score = len(tokens & negative_words)
    pos_score = len(tokens & positive_words)
    if neg_score > pos_score:
        return "Negative"
    elif pos_score > neg_score:
        return "Positive"
    return "Neutral"


# ─────────────────────────────────────────────
# MODULE 2 — TICKET CLASSIFICATION
# ─────────────────────────────────────────────

CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Billing":   ["charged", "invoice", "refund", "billing", "payment", "subscription",
                  "billed", "price", "upgrade", "plan", "tax"],
    "Technical": ["crash", "error", "bug", "slow", "app", "login", "page", "feature",
                  "export", "upload", "android", "firefox", "mobile"],
    "Account":   ["password", "email", "account", "cancel", "sign", "reset", "change"],
    "Shipping":  ["order", "package", "delivered", "item", "received", "shipping",
                  "sent", "shirt", "days"],
    "General":   ["how", "help", "add", "information", "method"],
}


def classify_ticket(text: str) -> str:
    """Classify a ticket into a category based on keyword matching."""
    tokens = tokenize(text)
    scores: Dict[str, int] = {cat: 0 for cat in CATEGORY_KEYWORDS}
    for token in tokens:
        for cat, keywords in CATEGORY_KEYWORDS.items():
            if token in keywords:
                scores[cat] += 1
    best = max(scores, key=lambda c: scores[c])
    return best if scores[best] > 0 else "General"


def evaluate_classifier(tickets: List[Dict]) -> Dict:
    """Compare predicted vs actual category labels."""
    correct = 0
    results = []
    for t in tickets:
        predicted = classify_ticket(t["text"])
        actual = t["category"]
        match = predicted == actual
        if match:
            correct += 1
        results.append({"id": t["id"], "actual": actual, "predicted": predicted, "correct": match})
    accuracy = correct / len(tickets) * 100
    return {"accuracy": accuracy, "details": results}


# ─────────────────────────────────────────────
# MODULE 3 — RESPONSE TIME ANALYTICS
# ─────────────────────────────────────────────

FMT = "%Y-%m-%d %H:%M"


def parse_ticket_times(tickets: List[Dict]) -> List[Dict]:
    """Add resolution_hours field to each ticket."""
    enriched = []
    for t in tickets:
        created  = datetime.strptime(t["created"],  FMT)
        resolved = datetime.strptime(t["resolved"], FMT)
        hours    = (resolved - created).total_seconds() / 3600
        enriched.append({**t, "resolution_hours": round(hours, 2)})
    return enriched


def response_time_stats(tickets: List[Dict]) -> Dict:
    """Compute avg, min, max, and per-category resolution times."""
    enriched = parse_ticket_times(tickets)
    hours = [t["resolution_hours"] for t in enriched]

    by_category: Dict[str, List[float]] = defaultdict(list)
    for t in enriched:
        by_category[t["category"]].append(t["resolution_hours"])

    cat_avg = {cat: round(sum(v) / len(v), 2) for cat, v in by_category.items()}

    return {
        "overall_avg_hours":  round(sum(hours) / len(hours), 2),
        "min_hours":          min(hours),
        "max_hours":          max(hours),
        "by_category_avg":    cat_avg,
        "slowest_tickets":    sorted(enriched, key=lambda x: x["resolution_hours"], reverse=True)[:3],
    }


def sla_compliance(tickets: List[Dict], sla_hours: float = 24.0) -> Dict:
    """Check how many tickets were resolved within SLA."""
    enriched = parse_ticket_times(tickets)
    compliant = [t for t in enriched if t["resolution_hours"] <= sla_hours]
    rate = len(compliant) / len(enriched) * 100
    return {
        "sla_hours":        sla_hours,
        "total_tickets":    len(enriched),
        "compliant":        len(compliant),
        "breach":           len(enriched) - len(compliant),
        "compliance_rate":  round(rate, 1),
    }


# ─────────────────────────────────────────────
# MODULE 4 — SUPPORT PERFORMANCE DASHBOARD
# ─────────────────────────────────────────────

def agent_performance(tickets: List[Dict]) -> Dict[str, Dict]:
    """Aggregate per-agent: ticket count, avg resolution time, categories handled."""
    enriched = parse_ticket_times(tickets)
    perf: Dict[str, Dict] = defaultdict(lambda: {"tickets": 0, "total_hours": 0.0, "categories": []})

    for t in enriched:
        a = t["agent"]
        perf[a]["tickets"]     += 1
        perf[a]["total_hours"] += t["resolution_hours"]
        perf[a]["categories"].append(t["category"])

    summary = {}
    for agent, data in perf.items():
        cats = Counter(data["categories"])
        summary[agent] = {
            "total_tickets":    data["tickets"],
            "avg_resolution_h": round(data["total_hours"] / data["tickets"], 2),
            "top_category":     cats.most_common(1)[0][0],
        }
    return summary


def bar(value: float, max_value: float, width: int = 30) -> str:
    """Render a simple ASCII bar."""
    filled = int((value / max_value) * width) if max_value else 0
    return "█" * filled + "░" * (width - filled)


def print_dashboard(tickets: List[Dict]) -> None:
    """Print a text-based analytics dashboard to the terminal."""
    sep  = "─" * 60
    sep2 = "═" * 60

    print(f"\n{sep2}")
    print("  📊  CUSTOMER SUPPORT TICKET ANALYTICS DASHBOARD")
    print(sep2)

    # ── Overview ──────────────────────────────────────────────
    print(f"\n{'[OVERVIEW]':─<60}")
    print(f"  Total tickets analysed : {len(tickets)}")
    cats = Counter(t["category"] for t in tickets)
    max_count = max(cats.values())
    for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {cat:<12}  {bar(count, max_count, 20)}  {count}")

    # ── NLP / Keywords ────────────────────────────────────────
    print(f"\n{'[TOP KEYWORDS]':─<60}")
    keywords = get_top_keywords(tickets, top_n=8)
    max_kw = keywords[0][1] if keywords else 1
    for word, freq in keywords:
        print(f"  {word:<18}  {bar(freq, max_kw, 20)}  {freq}")

    # ── Sentiment ─────────────────────────────────────────────
    print(f"\n{'[SENTIMENT DISTRIBUTION]':─<60}")
    sentiments = Counter(get_sentiment(t["text"]) for t in tickets)
    for label in ["Negative", "Neutral", "Positive"]:
        count = sentiments.get(label, 0)
        print(f"  {label:<10}  {bar(count, len(tickets), 20)}  {count}")

    # ── Classification Accuracy ───────────────────────────────
    print(f"\n{'[TICKET CLASSIFICATION ACCURACY]':─<60}")
    eval_result = evaluate_classifier(tickets)
    print(f"  Accuracy: {eval_result['accuracy']:.1f}%")
    print(f"  {'ID':<5} {'Actual':<12} {'Predicted':<12} {'✓/✗'}")
    for d in eval_result["details"]:
        mark = "✓" if d["correct"] else "✗"
        print(f"  {d['id']:<5} {d['actual']:<12} {d['predicted']:<12} {mark}")

    # ── Response Time ──────────────────────────────────────────
    print(f"\n{'[RESPONSE TIME ANALYTICS]':─<60}")
    rt = response_time_stats(tickets)
    print(f"  Overall avg : {rt['overall_avg_hours']} hrs")
    print(f"  Fastest     : {rt['min_hours']} hrs")
    print(f"  Slowest     : {rt['max_hours']} hrs")
    print(f"\n  Avg resolution by category:")
    max_h = max(rt["by_category_avg"].values()) if rt["by_category_avg"] else 1
    for cat, avg in sorted(rt["by_category_avg"].items(), key=lambda x: -x[1]):
        print(f"  {cat:<12}  {bar(avg, max_h, 20)}  {avg} hrs")

    print(f"\n  Top 3 slowest tickets:")
    for t in rt["slowest_tickets"]:
        print(f"    Ticket #{t['id']} | {t['category']:<10} | {t['resolution_hours']} hrs | {t['text'][:55]}…")

    # ── SLA Compliance ─────────────────────────────────────────
    print(f"\n{'[SLA COMPLIANCE  (≤ 24 hrs)]':─<60}")
    sla = sla_compliance(tickets)
    print(f"  Compliant : {sla['compliant']}/{sla['total_tickets']}  ({sla['compliance_rate']}%)")
    print(f"  Breached  : {sla['breach']}")

    # ── Agent Performance ──────────────────────────────────────
    print(f"\n{'[AGENT PERFORMANCE]':─<60}")
    agents = agent_performance(tickets)
    print(f"  {'Agent':<10} {'Tickets':<10} {'Avg Res (hrs)':<16} {'Top Category'}")
    print(f"  {'─'*8:<10} {'─'*7:<10} {'─'*13:<16} {'─'*12}")
    for agent, data in sorted(agents.items()):
        print(f"  {agent:<10} {data['total_tickets']:<10} {data['avg_resolution_h']:<16} {data['top_category']}")

    print(f"\n{sep2}")
    print("  ✅  Analysis complete. Improve support efficiency & reduce resolution time.")
    print(f"{sep2}\n")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print_dashboard(SAMPLE_TICKETS)
