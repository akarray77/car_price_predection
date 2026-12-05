"""Prepare and apply evidence-based asking-price corrections. No network access."""
import argparse
import csv
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory

LOW, HIGH = Decimal("3000"), Decimal("500000")
# Screening flags, not proof that a seller used a placeholder.
PLACEHOLDERS = {Decimal(x) for x in ("111", "123", "222", "333", "444",
    "999", "1000", "1111", "1234", "1230", "1243", "1231", "1111111",
    "999999", "99999999", "11111111")}
REVIEW_FIELDS = ["listing_id", "brand", "model", "year", "region",
    "price_raw_tnd", "candidate_price_tnd", "candidate_rule",
    "decision", "verified_price_tnd", "evidence_source", "evidence_note"]

def number(value):
    # Match the initial audit: remove whitespace, parse decimal notation.
    # Ambiguous comma formats are left for manual review.
    value = re.sub(r"\s+", "", str(value))
    try:
        p = Decimal(value)
        return p if p.is_finite() else None
    except InvalidOperation:
        return None

def in_range(p):
    return p is not None and LOW <= p <= HIGH

def fmt(p):
    return "" if p is None else format(p, "f")

def propose(raw):
    p = number(raw)
    if in_range(p):
        return None, "within_initial_range"
    if p is None or p <= 0:
        return None, "invalid_or_unparsed"
    if p in PLACEHOLDERS:
        return None, "possible_placeholder"
    if Decimal("3") <= p <= Decimal("500") and in_range(p * 1000):
        return p * 1000, "possible_thousands"
    if p >= 3000000 and p % 1000 == 0 and in_range(p / 1000):
        return p / 1000, "possible_millimes"
    return None, "ambiguous_manual_review"

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        fields = r.fieldnames
        if not fields:
            raise ValueError(f"No CSV header: {path}")
        rows = list(r)
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ValueError(f"Malformed CSV row: {path}")
        return fields, rows

def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects previously reviewed files.
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def check_ids(rows):
    ids = [r["listing_id"] for r in rows]
    if any(not re.fullmatch(r"[0-9a-fA-F]{24}", x) for x in ids):
        raise ValueError("Missing or invalid listing ID")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate IDs in CSV; audit before price correction")

def prepare(raw_path, review_path):
    fields, rows = read_csv(raw_path)
    if not set(REVIEW_FIELDS[:6]).issubset(fields):
        raise ValueError("Unexpected raw dataset schema")
    check_ids(rows)
    result = []
    counts = Counter()
    for r in rows:
        candidate, rule = propose(r["price_raw_tnd"])
        if rule == "within_initial_range":
            continue
        counts[rule] += 1
        entry = {k: r[k] for k in REVIEW_FIELDS[:6]}
        entry.update(candidate_price_tnd=fmt(candidate), candidate_rule=rule,
                     decision="pending", verified_price_tnd="",
                     evidence_source="", evidence_note="")
        result.append(entry)
    write_csv(review_path, REVIEW_FIELDS, result)
    print(f"Raw records: {len(rows)} | Flagged for review: {len(result)}")
    for key, count in sorted(counts.items()):
        print(f"{key}: {count}")
    print(f"Review CSV: {review_path}")
    print("All proposed values are unverified; no price has been changed.")

def apply(raw_path, review_path, output_path, log_path):
    fields, rows = read_csv(raw_path)
    review_fields, reviews = read_csv(review_path)
    if not set(REVIEW_FIELDS).issubset(review_fields):
        raise ValueError("Unexpected review CSV schema")
    check_ids(rows)
    check_ids(reviews)
    by_id = {r["listing_id"]: r for r in rows}
    reviewed = {r["listing_id"]: r for r in reviews}
    flagged = {r["listing_id"] for r in rows if not in_range(number(r["price_raw_tnd"]))}
    if set(reviewed) != flagged:
        raise ValueError("Review IDs do not match the flagged raw records")
    counts = Counter()
    logs = []
    for i, r in reviewed.items():
        original = by_id[i]
        if r["price_raw_tnd"] != original["price_raw_tnd"]:
            raise ValueError(f"Raw price mismatch for {i}; check source or spreadsheet formatting")
        decision = r["decision"].strip().lower()
        if decision not in {"pending", "reject", "approve"}:
            raise ValueError(f"Invalid decision for {i}: {decision}")
        counts[decision] += 1
        corrected = ""
        if decision == "approve":
            p = number(r["verified_price_tnd"])
            if not in_range(p):
                raise ValueError(f"Approved price outside current bounds for {i}")
            if r["evidence_source"].strip().lower() not in {"title", "description", "original_screenshot", "seller_confirmation"}:
                raise ValueError(f"Evidence source required for {i}")
            if not r["evidence_note"].strip():
                raise ValueError(f"Evidence note required for {i}")
            corrected = fmt(p)
            original["price_raw_tnd"] = corrected
        # Pending/rejected values stay as originally scraped; the existing
        # conservative cleaning rules can still exclude them.
        logs.append({"listing_id": i, "original_price_tnd": r["price_raw_tnd"],
                     "corrected_price_tnd": corrected, "decision": decision,
                     "candidate_rule": r["candidate_rule"],
                     "evidence_source": r["evidence_source"],
                     "evidence_note": r["evidence_note"]})
    paths = [p.resolve() for p in (raw_path, review_path, output_path, log_path)]
    if len(set(paths)) != len(paths) or output_path.exists() or log_path.exists():
        raise ValueError("Output/log must be new files, separate from the inputs")
    write_csv(output_path, fields, rows)
    write_csv(log_path, ["listing_id", "original_price_tnd", "corrected_price_tnd",
                        "decision", "candidate_rule", "evidence_source", "evidence_note"], logs)
    print(f"Approved corrections: {counts['approve']} | Pending: {counts['pending']} | Rejected: {counts['reject']}")
    print(f"Records in staged dataset: {len(rows)}")
    print(f"Staged input for cleaning: {output_path}")
    print(f"Correction history: {log_path}")
    print("Original dataset unchanged. Evidence is supplied and verified by the reviewer, not by this script.")

def self_test():
    assert propose("42.5")[0] == Decimal("42500")
    assert propose("75 000 000")[0] == Decimal("75000")
    assert propose("1234")[0] is None
    assert propose("123")[0] is None
    assert propose("35000")[1] == "within_initial_range"
    assert propose("NaN")[0] is None
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        raw, review, output, log = (folder / n for n in ("raw.csv", "review.csv", "corrected.csv", "log.csv"))
        fields = REVIEW_FIELDS[:6]
        data = [dict(listing_id=c*24, brand="Test", model="Car", year="2020", region="test", price_raw_tnd=p)
                for c,p in [("a","42.5"),("b","1234"),("c","35000"),("d","75000000")]]
        write_csv(raw, fields, data)
        before = raw.read_bytes()
        prepare(raw, review)
        rf, rr = read_csv(review)
        rr[0].update(decision="approve", verified_price_tnd="42500", evidence_source="title",
                     evidence_note="Synthetic example: title explicitly says 42500 DT")
        rr[1]["decision"] = "reject"
        review.unlink()
        write_csv(review, rf, rr)
        apply(raw, review, output, log)
        _, got = read_csv(output)
        assert [r["price_raw_tnd"] for r in got] == ["42500","1234","35000","75000000"]
        assert raw.read_bytes() == before
    print("Self-test passed (synthetic data only).")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "apply", "self-test"])
    p.add_argument("--input", type=Path, default=Path("data/cars_dataset.csv"))
    p.add_argument("--review", type=Path, default=Path("data/price_review.csv"))
    p.add_argument("--output", type=Path, default=Path("data/cars_price_validated.csv"))
    p.add_argument("--log", type=Path, default=Path("data/price_correction_log.csv"))
    args = p.parse_args()
    try:
        if args.mode == "prepare":
            prepare(args.input, args.review)
        elif args.mode == "apply":
            apply(args.input, args.review, args.output, args.log)
        else:
            self_test()
    except (ValueError, OSError, KeyError) as exc:
        p.exit(1, f"Error: {exc}\n")

if __name__ == "__main__":
    main()
