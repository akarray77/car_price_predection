import argparse
import csv
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, unquote
# ==========================================
# 1. CONFIGURATION
# ==========================================
URL = "https://www.tayara.tn/listing/c/v%C3%A9hicules/voitures/"
LABELS = {
    "Kilométrage": "mileage_raw",
    "Couleur du véhicule": "color",
    "Etat du véhicule": "condition",
    "État du véhicule": "condition",
    "Boite": "transmission",
    "Boîte": "transmission",
    "Année": "year",
    "Cylindrée": "engine_size",
    "Marque": "brand",
    "Modèle": "model",
    "Puissance fiscale": "fiscal_power",
    "Type de carrosserie": "body_type",
    "Carburant": "fuel",
}
FIELDS = [
    "listing_id",
    "scraped_at_utc",
    "region",
    "price_raw_tnd"
] + list(dict.fromkeys(LABELS.values()))
PRICE = re.compile(
    r"(?im)^\s*([0-9][0-9 \u00a0\u202f.,]*)\s*(?:DT|TND)\s*$"
)
ID = re.compile(r"^[0-9a-f]{24}$", re.I)
# ==========================================
# 2. EXTRACT LISTING INFORMATION
# ==========================================


def listing_info(url):
    u = urlparse(url)
    if u.scheme != "https" or u.hostname not in (
        "www.tayara.tn",
        "tayara.tn"
    ):
        return None
    parts = [
        unquote(p)
        for p in u.path.strip("/").split("/")
    ]
    if (
        len(parts) >= 2
        and parts[0] == "item"
        and ID.fullmatch(parts[-1])
    ):
        if len(parts) == 2:
            return parts[-1], ""
        if parts[1].casefold() == "voitures":
            region = parts[2] if len(parts) > 3 else ""
            return parts[-1], region
    return None
# ==========================================
# 3. EXTRACT CAR CHARACTERISTICS
# ==========================================


def parse_criteria(text):
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]
    start = next(
        (
            i for i, line in enumerate(lines)
            if line.casefold() == "critères"
        ),
        None
    )
    if start is None:
        return {}
    pattern = re.compile(
        r"^("
        + "|".join(
            re.escape(k)
            for k in sorted(
                LABELS,
                key=len,
                reverse=True
            )
        )
        + r")(?=\s|:|$)\s*:?\s*(.*)$",
        re.I
    )
    keys = {
        k.casefold(): v
        for k, v in LABELS.items()
    }
    result = {}
    for i in range(
        start + 1,
        min(start + 32, len(lines))
    ):
        line = lines[i]
        if line.casefold() in (
            "description",
            "aide",
            "annonces similaires",
            "acheter et vendre gratuitement près de chez vous"
        ):
            break
        match = pattern.match(line)
        if not match:
            continue
        value = match.group(2).strip()
        if (
            not value
            and i + 1 < len(lines)
            and not pattern.match(lines[i + 1])
        ):
            value = lines[i + 1].strip()
        if value and len(value) <= 60:
            # Avoid storing phone numbers or emails
            if (
                "@" not in value
                and not re.fullmatch(
                    r"(?:\+?216\s*)?[245679]\d{7}",
                    value.replace(" ", "")
                )
            ):
                result[
                    keys[match.group(1).casefold()]
                ] = value
    return result
# ==========================================
# 4. EXTRACT CAR PRICE
# ==========================================


def parse_price(text, title):
    lines = text.splitlines()
    idx = next(
        (
            i for i, line in enumerate(lines)
            if line.strip() == title.strip()
        ),
        None
    )
    if idx is None:
        return ""
    section = "\n".join(
        lines[idx + 1:idx + 20]
    )
    section = re.split(
        r"(?im)^\s*(?:Description|Critères)\s*$",
        section,
        maxsplit=1
    )[0]
    match = PRICE.search(section)
    return match.group(1).strip() if match else ""
# ==========================================
# 5. OFFLINE SELF-TEST
# ==========================================


def self_test():
    sample = (
        "Example car\n"
        "29 500 DT\n"
        "Ariana\n"
        "Description\n"
        "Not stored\n"
        "Critères\n"
        "Kilométrage 176\n"
        "Marque\n"
        "Renault\n"
        "Modèle Capture\n"
        "Boîte Automatique\n"
        "Année 2016\n"
        "Carburant Essence\n"
        "Aide"
    )
    fields = parse_criteria(sample)
    assert fields["mileage_raw"] == "176"
    assert fields["brand"] == "Renault"
    assert fields["year"] == "2016"
    assert fields["transmission"] == "Automatique"
    assert parse_price(
        sample,
        "Example car"
    ) == "29 500"
    assert parse_price(
        "Example car\nDescription\n20 000 DT",
        "Example car"
    ) == ""
    assert listing_info(
        "https://www.tayara.tn/item/voitures/ariana/ariana/example/"
        + "a" * 24 + "/"
    ) == ("a" * 24, "ariana")
    assert listing_info(
        "https://example.com/item/" + "a" * 24
    ) is None
    print(
        "Offline parser checks passed "
        "(synthetic test; no website accessed)."
    )
# ==========================================
# 6. MAIN SCRAPING FUNCTION
# ==========================================


def load_ids(path, fields):
    if not path.exists():
        return set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected CSV columns: {path}")
        return {row["listing_id"] for row in reader if row.get("listing_id")}


def append_row(path, fields, row):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Tayara Car Price Scraper V5")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--pages", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--max-visits", type=int, default=60, choices=range(1, 101), metavar="1-100")
    parser.add_argument("--output", type=Path, default=Path("data/cars_dataset.csv"))
    parser.add_argument("--permission-confirmed", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.csv"
            append_row(p, FIELDS, {"listing_id": "a" * 24})
            append_row(p, FIELDS, {"listing_id": "b" * 24})
            assert load_ids(p, FIELDS) == {"a" * 24, "b" * 24}
        print("CSV append and resume checks passed.")
        return
    if not 1 <= args.limit <= 5000 or args.start_page < 1:
        parser.error("Use a target from 1 to 5000 and a positive start page.")
    if not args.permission_confirmed:
        parser.error("Academic-use authorization required.")
    from selenium import webdriver
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.common.exceptions import TimeoutException, WebDriverException

    args.output.parent.mkdir(parents=True, exist_ok=True)
    skip_path = args.output.with_name(args.output.stem + "_skipped.csv")
    skip_fields = ["listing_id", "reason", "checked_at_utc"]
    try:
        existing = load_ids(args.output, FIELDS)
        ignored = load_ids(skip_path, skip_fields)
    except ValueError as exc:
        parser.error(str(exc))
    initial = len(existing)
    print(f"V5 | Existing: {initial} | Target: {args.limit} | Logged skips: {len(ignored)}")
    if initial >= args.limit:
        print("Target already reached.")
        return

    options = webdriver.ChromeOptions()
    options.page_load_strategy = "eager"
    options.add_argument("--start-maximized")
    driver = webdriver.Chrome(options=options)
    driver.set_page_load_timeout(90)
    wait = WebDriverWait(driver, 30)
    saved = skipped = visited = 0
    seen_pages = set()
    stop_reason = "Page batch finished"

    class AccessProblem(Exception):
        pass

    def check_access():
        text = driver.execute_script("return document.title + '\\n' + (document.body ? document.body.innerText : '');").casefold()
        if any(marker in text for marker in (
            "access denied", "too many requests", "verify you are human",
            "captcha", "accès refusé", "rate limit exceeded", "just a moment..."
        )):
            raise AccessProblem("Access restriction detected; stop and review manually.")

    def snapshot_links(d):
        check_access()
        anchors = d.execute_script('''
            return Array.from(document.querySelectorAll('a[href*="/item/"]'))
                .map(a => ({href: a.href, text: a.innerText || ""}));
        ''')
        result = {}
        for a in anchors:
            info = listing_info(a["href"])
            if info and (info[1] or "voitures" in a["text"].casefold()):
                result.setdefault(info[0], a["href"])
        return result or False

    def snapshot_ad(d):
        check_access()
        page = d.execute_script('''
            const h = document.querySelector('h1');
            return {title: h ? h.innerText : "", text: document.body ? document.body.innerText : ""};
        ''')
        attrs = parse_criteria(page["text"])
        if not page["title"] or not attrs:
            return False
        return attrs, parse_price(page["text"], page["title"])

    try:
        for page in range(args.start_page, args.start_page + args.pages):
            if len(existing) >= args.limit or visited >= args.max_visits:
                break
            print(f"\nPAGE {page}")
            time.sleep(5)
            driver.get(f"{URL}?page={page}")
            page_links = wait.until(snapshot_links)
            time.sleep(3)
            page_links = wait.until(snapshot_links)
            current = urlparse(driver.current_url)
            if current.hostname not in ("www.tayara.tn", "tayara.tn") or not current.path.startswith("/listing/"):
                raise AccessProblem("Unexpected listing page redirect.")
            signature = frozenset(page_links)
            if signature in seen_pages:
                stop_reason = "Repeated page; review pagination"
                break
            seen_pages.add(signature)
            candidates = [(i, u) for i, u in page_links.items() if i not in existing and i not in ignored]
            print(f"Links: {len(page_links)} | New candidates: {len(candidates)}")
            for listing_id, href in candidates:
                if len(existing) >= args.limit or visited >= args.max_visits:
                    break
                time.sleep(5)
                visited += 1
                driver.get(href)
                check_access()
                info = listing_info(driver.current_url)
                if not info or info[0] != listing_id:
                    print(f"Expected URL: {href}")
                    print(f"Current URL: {driver.current_url}")
                    print(f"Page title: {driver.title}")
                    print(f"Listing ID: {listing_id}")

                    raise AccessProblem("Unexpected advertisement redirect.")
                attrs, price = wait.until(snapshot_ad)
                # Give asynchronously loaded fields an additional moment before logging a skip.
                if not price or not attrs.get("brand") or not attrs.get("model"):
                    time.sleep(3)
                    attrs, price = wait.until(snapshot_ad)
                check_access()
                info = listing_info(driver.current_url)
                if not info or info[0] != listing_id:
                    raise AccessProblem("Unexpected advertisement redirect.")
                missing = [key for key, val in (("price", price), ("brand", attrs.get("brand")), ("model", attrs.get("model"))) if not val]
                stamp = datetime.now(timezone.utc).isoformat()
                if missing:
                    reason = "missing " + ", ".join(missing)
                    append_row(skip_path, skip_fields, {"listing_id": listing_id, "reason": reason, "checked_at_utc": stamp})
                    ignored.add(listing_id)
                    skipped += 1
                    print(f"SKIPPED: {listing_id} | {reason}")
                    continue
                row = {"listing_id": listing_id, "scraped_at_utc": stamp,
                       "region": info[1] or listing_info(href)[1], "price_raw_tnd": price}
                row.update(attrs)
                append_row(args.output, FIELDS, row)
                existing.add(listing_id)
                saved += 1
                print(f"SAVED: {attrs['brand']} {attrs['model']} | {price} TND | {len(existing)}/{args.limit}")
        if len(existing) >= args.limit:
            stop_reason = "Dataset target reached"
        elif visited >= args.max_visits:
            stop_reason = "Visit limit reached; resume this page batch if authorized"
    except AccessProblem as exc:
        stop_reason = str(exc)
    except (TimeoutException, WebDriverException) as exc:
        stop_reason = f"{type(exc).__name__}; stop and review browser/site manually"
    except KeyboardInterrupt:
        stop_reason = "Interrupted by user"
    finally:
        try:
            driver.quit()
        except WebDriverException:
            pass
        print("\nFINAL SCRAPING REPORT")
        print(f"Previous: {initial} | New: {saved} | Skipped: {skipped} | Visited: {visited}")
        print(f"Total unique IDs: {len(existing)} | Output: {args.output}")
        print(f"Skip log: {skip_path} | Stop reason: {stop_reason}")


if __name__ == "__main__":
    main()
