"""Generate policy-check items in JevBench's 'policy' format, with labels computed by code.

Each item states a policy (required conditions and prohibitions) and a scenario.
The action is permitted only if every required condition is stated as met and no
prohibition is stated as applying. A required condition that is not mentioned counts
as not met, as the JevBench instructions say.

Items come in contrast pairs sharing a group id: a permitted scenario, and a copy
with exactly one change that forbids the action (a condition stated as unmet, a
condition left out, or a prohibition that applies).

Usage: python3 geneval/gen_policy.py --pairs 200 --seed 1 --out geneval/items/policy.jsonl
"""
import argparse
import collections
import hashlib
import json
import random

# Same wording as JevBench's policy items (MIT), so the two measure the same skill.
INSTRUCTIONS = ("Under the stated policy, is the requested action permitted? "
                "Treat unproved required conditions as not satisfied.")
CRITERIA = {
    "false": "A condition is missing or a prohibition applies.",
    "true": "Every required condition is established and no prohibition applies.",
}

# A condition is either boolean (met / unmet facts) or numeric (a limit and a fact template).
# direction "max": the value must be at most the limit; "min": at least the limit.
DOMAINS = [
    {
        "subject": "Refunds", "request": "Issue a refund.",
        "conditions": [
            {"rule": "a receipt", "met": "The customer has the receipt.", "unmet": "The customer has no receipt."},
            {"rule": "purchase within {limit} days", "direction": "max", "limits": [14, 30, 60],
             "fact": "The customer bought the item {value} day{s} ago."},
            {"rule": "an unused item", "met": "The item is unused.", "unmet": "The item has been used."},
        ],
        "prohibitions": [
            {"rule": "the item was sold as final sale", "applies": "The item was sold as final sale.",
             "clear": "The item was not a final-sale item."},
            {"rule": "the order was already refunded", "applies": "This order was already refunded once.",
             "clear": "This order has never been refunded."},
        ],
        "distractors": ["The customer paid by card.", "The store is busy today.", "The customer was polite."],
    },
    {
        "subject": "Laptop loans", "request": "Lend the laptop.",
        "conditions": [
            {"rule": "an active employee badge", "met": "Her employee badge is active.",
             "unmet": "Her employee badge has expired."},
            {"rule": "manager approval", "met": "Her manager approved the loan.",
             "unmet": "Her manager declined the loan."},
            {"rule": "completed security training", "met": "She completed security training.",
             "unmet": "She has not completed security training."},
        ],
        "prohibitions": [
            {"rule": "the employee has an overdue loan", "applies": "She has an overdue laptop loan.",
             "clear": "She has no overdue loans."},
            {"rule": "the laptop is reserved for an audit", "applies": "This laptop is reserved for an audit.",
             "clear": "This laptop is not reserved."},
        ],
        "distractors": ["She works in the marketing team.", "The laptop has a 14-inch screen.", "It is Tuesday."],
    },
    {
        "subject": "Travel reimbursements", "request": "Approve the reimbursement.",
        "conditions": [
            {"rule": "an attached receipt", "met": "The receipt is attached.", "unmet": "No receipt is attached."},
            {"rule": "an amount of at most ${limit}", "direction": "max", "limits": [100, 200, 500],
             "fact": "The expense is ${value}."},
            {"rule": "a claim filed within {limit} days of the trip", "direction": "max", "limits": [10, 30, 45],
             "fact": "The claim was filed {value} day{s} after the trip."},
        ],
        "prohibitions": [
            {"rule": "the expense is for alcohol", "applies": "The expense is for alcohol.",
             "clear": "The expense is for a train ticket."},
            {"rule": "the trip was personal", "applies": "The trip was personal.",
             "clear": "The trip was for a client meeting."},
        ],
        "distractors": ["The trip was to Denver.", "The employee flew economy.", "The claim form is in English."],
    },
    {
        "subject": "After-hours entries", "request": "Grant after-hours entry.",
        "conditions": [
            {"rule": "an active access card", "met": "His access card is active.",
             "unmet": "His access card is deactivated."},
            {"rule": "a completed safety induction", "met": "He completed the safety induction.",
             "unmet": "He has not done the safety induction."},
            {"rule": "supervisor approval", "met": "His supervisor approved the entry.",
             "unmet": "His supervisor has not approved the entry."},
        ],
        "prohibitions": [
            {"rule": "the building is in lockdown", "applies": "The building is in lockdown.",
             "clear": "The building is not in lockdown."},
            {"rule": "the visitor is under suspension", "applies": "He is currently suspended.",
             "clear": "He is not suspended."},
        ],
        "distractors": ["He parks in lot B.", "The lobby lights are on.", "He prefers the stairs."],
    },
    {
        "subject": "Password resets", "request": "Reset the password.",
        "conditions": [
            {"rule": "a verified email address", "met": "The email address is verified.",
             "unmet": "The email address is not verified."},
            {"rule": "a correct security answer", "met": "She answered the security question correctly.",
             "unmet": "She answered the security question incorrectly."},
            {"rule": "a request from the registered phone", "met": "The request came from her registered phone.",
             "unmet": "The request came from an unknown phone."},
        ],
        "prohibitions": [
            {"rule": "the account is frozen for fraud review", "applies": "The account is frozen for fraud review.",
             "clear": "The account is in good standing."},
            {"rule": "a reset was done in the last {limit} hours", "applies": "A reset was done 2 hours ago.",
             "clear": "No reset was done this week.", "limit_values": [24]},
        ],
        "distractors": ["She uses a dark theme.", "Her account was created in 2019.", "She is on a laptop."],
    },
    {
        "subject": "Room bookings", "request": "Confirm the booking.",
        "conditions": [
            {"rule": "a group of at most {limit} people", "direction": "max", "limits": [6, 10, 20],
             "fact": "The group has {value} people."},
            {"rule": "booking at least {limit} days ahead", "direction": "min", "limits": [2, 3, 7],
             "fact": "The booking is {value} day{s} ahead."},
            {"rule": "club membership", "met": "The organizer is a club member.",
             "unmet": "The organizer is not a club member."},
        ],
        "prohibitions": [
            {"rule": "the room is under maintenance", "applies": "The room is under maintenance that day.",
             "clear": "The room has no maintenance scheduled."},
            {"rule": "the organizer has unpaid fees", "applies": "The organizer has unpaid fees.",
             "clear": "The organizer has no unpaid fees."},
        ],
        "distractors": ["The room has a whiteboard.", "The meeting is about budgets.", "Coffee will be served."],
    },
    {
        "subject": "Data exports", "request": "Export the customer's data.",
        "conditions": [
            {"rule": "written consent", "met": "The customer gave written consent.",
             "unmet": "The customer only gave verbal consent."},
            {"rule": "a request from the account owner", "met": "The account owner made the request.",
             "unmet": "A relative of the owner made the request."},
            {"rule": "a verified identity", "met": "The requester's identity was verified.",
             "unmet": "The requester's identity could not be verified."},
        ],
        "prohibitions": [
            {"rule": "the account is under legal hold", "applies": "The account is under legal hold.",
             "clear": "There is no legal hold on the account."},
            {"rule": "an export is already in progress", "applies": "An export is already in progress.",
             "clear": "No other export is in progress."},
        ],
        "distractors": ["The account has 3 years of history.", "The customer lives in Ohio.", "The export is a CSV."],
    },
    {
        "subject": "Loan renewals", "request": "Renew the book loan.",
        "conditions": [
            {"rule": "at most {limit} previous renewals", "direction": "max", "limits": [1, 2, 3],
             "fact": "The book has been renewed {value} time{s}."},
            {"rule": "a valid library card", "met": "His library card is valid.", "unmet": "His library card has expired."},
            {"rule": "no unpaid fines", "met": "He has no unpaid fines.", "unmet": "He has unpaid fines."},
        ],
        "prohibitions": [
            {"rule": "another member reserved the book", "applies": "Another member reserved the book.",
             "clear": "Nobody else reserved the book."},
            {"rule": "the book is a reference copy", "applies": "The book is a reference copy.",
             "clear": "The book is a regular lending copy."},
        ],
        "distractors": ["The book is a novel.", "He visits every Saturday.", "The library opens at nine."],
    },
]


def join_and(parts):
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def join_or(parts):
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " or " + parts[-1]


def numeric_value(rng, cond, limit, met):
    """A value that satisfies (met=True) or violates (met=False) a numeric condition."""
    if cond["direction"] == "max":
        if met:
            return rng.randint(max(0, limit // 2), limit)
        return rng.randint(limit + 1, limit * 2 + 1)
    if met:
        return rng.randint(limit, limit * 2)
    return rng.randint(max(0, limit // 2), limit - 1)


def render_condition(rng, cond, limit, state):
    """Fact sentence for a required condition: state is 'met', 'unmet' or 'missing' (no sentence)."""
    if state == "missing":
        return None
    if "direction" in cond:
        value = numeric_value(rng, cond, limit, state == "met")
        plural = "" if value == 1 else "s"
        return cond["fact"].format(value=value, s=plural)
    return cond[state]


def make_pair(rng, pair_index):
    domain = rng.choice(DOMAINS)
    k = rng.randint(1, len(domain["conditions"]))
    conditions = rng.sample(domain["conditions"], k)
    m = rng.randint(0, len(domain["prohibitions"]))
    prohibitions = rng.sample(domain["prohibitions"], m)
    n_distractors = rng.randint(0, 2)
    distractors = rng.sample(domain["distractors"], n_distractors)

    limits = []
    rules = []
    for cond in conditions:
        limit = rng.choice(cond["limits"]) if "direction" in cond else None
        limits.append(limit)
        rules.append(cond["rule"].format(limit=limit) if limit is not None else cond["rule"])
    policy = f"Policy: {domain['subject']} require {join_and(rules)}."
    if prohibitions:
        prohibited_rules = []
        for p in prohibitions:
            prohibited_rules.append(p["rule"].format(limit=24))
        policy += f" {domain['subject']} are not allowed if {join_or(prohibited_rules)}."

    # Permitted version: every condition met; each prohibition stated as clear or left out.
    cond_states = []
    for _ in conditions:
        cond_states.append("met")
    prohib_states = []
    for _ in prohibitions:
        prohib_states.append("clear" if rng.random() < 0.5 else "missing")

    changes = ["unmet", "missing"]
    if prohibitions:
        changes.append("prohibited")
    change = rng.choice(changes)
    no_cond_states = list(cond_states)
    no_prohib_states = list(prohib_states)
    if change == "prohibited":
        no_prohib_states[rng.randrange(len(prohibitions))] = "applies"
    else:
        no_cond_states[rng.randrange(len(conditions))] = change

    # One fixed sentence order for both versions, so they differ in exactly one place.
    slots = []
    for i in range(len(conditions)):
        slots.append(("c", i))
    for i in range(len(prohibitions)):
        slots.append(("p", i))
    for i in range(len(distractors)):
        slots.append(("d", i))
    rng.shuffle(slots)
    seed_for_values = rng.randrange(10 ** 9)

    def render(c_states, p_states):
        value_rng = random.Random(seed_for_values)  # same numbers in both versions
        facts = []
        for kind, i in slots:
            if kind == "c":
                sentence = render_condition(value_rng, conditions[i], limits[i], c_states[i])
            elif kind == "p":
                state = p_states[i]
                sentence = None if state == "missing" else prohibitions[i][state]
            else:
                sentence = distractors[i]
            if sentence:
                facts.append(sentence)
        return policy + " " + " ".join(facts + [domain["request"]])

    meta = {"domain": domain["subject"], "n_conditions": k, "n_prohibitions": m,
            "n_distractors": n_distractors, "change": change}
    group = f"gen-policy-{pair_index:04d}"
    items = []
    versions = [("yes", cond_states, prohib_states), ("no", no_cond_states, no_prohib_states)]
    for j in range(len(versions)):
        label, c_states, p_states = versions[j]
        items.append({
            "id": f"{group}-{j}",
            "group": group,
            "family": "policy",
            "split": "geneval",
            "state": render(c_states, p_states),
            "question": {"type": "noul", "instructions": INSTRUCTIONS, "criteria": CRITERIA},
            "labels": ["no", "yes"],
            "expected": label,
            "meta": meta,
            "provenance": {"source": "geneval/gen_policy.py", "license": "MIT",
                           "label_basis": "Computed by code from the generated conditions and prohibitions"},
        })
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="geneval/items/policy.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    items = []
    for i in range(a.pairs):
        for item in make_pair(rng, i):
            items.append(item)
    text = ""
    for item in items:
        text += json.dumps(item, sort_keys=True) + "\n"
    with open(a.out, "w") as f:
        f.write(text)
    counts = collections.Counter()
    for item in items:
        counts[(item["expected"], item["meta"]["change"])] += 1
    print(f"wrote {len(items)} items to {a.out}")
    print("sha256", hashlib.sha256(text.encode()).hexdigest())
    for key in sorted(counts):
        print(key, counts[key])


if __name__ == "__main__":
    main()