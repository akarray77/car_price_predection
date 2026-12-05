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
def main():

    parser = argparse.ArgumentParser(
        description="Tayara Car Price Scraper V4.2"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        choices=range(1, 101)
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/cars_dataset.csv")
    )

    parser.add_argument(
        "--permission-confirmed",
        action="store_true"
    )

    parser.add_argument(
        "--self-test",
        action="store_true"
    )

    parser.add_argument(
        "--pages",
        type=int,
        default=5,
        choices=range(1, 6)
    )

    parser.add_argument(
        "--start-page",
        type=int,
        default=1
    )

    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    if not args.permission_confirmed:
        parser.error("Academic-use authorization required.")

    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC

    from selenium.common.exceptions import (
        TimeoutException,
        WebDriverException
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # =====================================
    # 1. LOAD EXISTING DATASET
    # =====================================

    existing_ids = set()

    if args.output.exists():

        with args.output.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:

            reader = csv.DictReader(file)

            if reader.fieldnames != FIELDS:
                parser.error("Unexpected CSV columns.")

            for row in reader:
                if row.get("listing_id"):
                    existing_ids.add(row["listing_id"])

    initial_count = len(existing_ids)

    print("=" * 50)
    print("TAYARA CAR PRICE SCRAPER V3")
    print("=" * 50)

    print(f"Existing advertisements: {initial_count}")
    print(f"Dataset target: {args.limit}")

    if initial_count >= args.limit:
        print("Dataset target already reached.")
        return

    # =====================================
    # 2. CHROME CONFIGURATION
    # =====================================

    options = webdriver.ChromeOptions()

    options.add_argument("--start-maximized")
    options.page_load_strategy = "eager"

    driver = webdriver.Chrome(options=options)

    driver.set_page_load_timeout(90)

    wait = WebDriverWait(driver, 20)

    saved = 0
    skipped = 0
    consecutive_timeouts = 0

    links = {}

    def access_problem():

        text = (
            driver.title + "\n" +
            driver.find_element(By.TAG_NAME, "body").text
        ).casefold()

        markers = [
            "access denied",
            "too many requests",
            "verify you are human",
            "captcha",
            "accès refusé"
        ]

        return any(marker in text for marker in markers)

    # =====================================
    # 3. COLLECT UNIQUE LINKS
    # =====================================

    def collect_links():

        anchors = driver.find_elements(
            By.CSS_SELECTOR,
            'a[href*="/item/"]'
        )

        for anchor in anchors:

            href = anchor.get_attribute("href") or ""

            info = listing_info(href)

            if info and (
                info[1] or
                "voitures" in anchor.text.casefold()
            ):

                listing_id = info[0]

                if listing_id not in existing_ids:
                    links.setdefault(listing_id, href)

    try:

        print("\nOpening Tayara...")

        try:
            driver.get(URL)
            print("Page navigation completed.")

        except TimeoutException:
            print("Timeout during page navigation.")
            print("Check Tayara manually in Chrome.")
            return

        print("Checking website access...")

        if access_problem():
            print("Access restriction detected. Stopping.")
            return

        print("Waiting for advertisement links...")

        try:
            WebDriverWait(driver, 30).until(
                EC.presence_of_element_located(
                    (By.CSS_SELECTOR, 'a[href*="/item/"]')
                )
            )

            print("Advertisement links detected successfully.")

        except TimeoutException:
            print("Page loaded, but no advertisement links found.")
            print("Page title:", driver.title)
            print("Current URL:", driver.current_url)
            return
        # =====================================
        # 4. AUTOMATIC PAGINATION
        # =====================================
        # =====================================
        # 4. AUTOMATIC PAGINATION
        # =====================================

        print("\nCollecting advertisement links...")

        max_pages = args.pages
        needed = args.limit - initial_count
        seen_pages = set()

        for page in range(
            args.start_page,
            args.start_page + max_pages
        ):

            print("\n" + "=" * 40)
            print(f"COLLECTING PAGE {page}")
            print("=" * 40)

            page_url = f"{URL}?page={page}"

            try:

                time.sleep(5)

                driver.get(page_url)

                if access_problem():
                    print("Access restriction detected.")
                    return

                WebDriverWait(driver, 30).until(
                    EC.presence_of_element_located(
                        (By.CSS_SELECTOR, 'a[href*="/item/"]')
                    )
                )

                time.sleep(3)

                if access_problem():
                    print("Access restriction detected.")
                    return

                print(f"Current URL: {driver.current_url}")

                previous_count = len(links)

                # Extract strings instead of WebElements
                anchors = driver.execute_script("""
                    return Array.from(
                        document.querySelectorAll('a[href*="/item/"]')
                    ).map(a => ({
                        href: a.href,
                        text: a.innerText || ""
                    }));
                """)

                page_ids = set()

                for anchor in anchors:

                    href = anchor["href"]

                    anchor_text = anchor["text"]

                    info = listing_info(href)

                    if info and (
                        info[1] or
                        "voitures" in anchor_text.casefold()
                    ):

                        listing_id = info[0]

                        page_ids.add(listing_id)

                        if listing_id not in existing_ids:

                            links.setdefault(
                                listing_id, href
                            )

                if not page_ids:
                    print("No car advertisements found.")
                    break

                signature = frozenset(page_ids)

                if signature in seen_pages:
                    print("Repeated page detected.")
                    print("Stopping pagination.")
                    break

                seen_pages.add(signature)

                new_count = len(links) - previous_count

                print(f"Links on page: {len(page_ids)}")
                print(f"New links: {new_count}")
                print(f"Total new links: {len(links)}")

            except TimeoutException:

                print(f"Timeout on page {page}.")
                print("Stopping for manual review.")
                return

            except WebDriverException as exc:

                print(f"Browser error on page {page}:")
                print(type(exc).__name__)
                print("Stopping for manual review.")
                return

        print("\n" + "=" * 40)
        print(f"TOTAL NEW LINKS: {len(links)}")
        print("=" * 40)

        selected = list(links.items())
        if not selected:

            print("No new advertisements available.")
            return

        # =====================================
        # 5. OPEN CSV IN APPEND MODE
        # =====================================

        new_file = not args.output.exists()

        with args.output.open(
            "a",
            newline="",
            encoding="utf-8-sig" if new_file else "utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=FIELDS
            )

            if new_file:
                writer.writeheader()

            # =====================================
            # 6. SCRAPE EACH ADVERTISEMENT
            # =====================================

            for index, (listing_id, href) in enumerate(
                selected, 1
            ):

                if listing_id in existing_ids:
                    continue

                time.sleep(5)

                print(
                    f"\nProcessing advertisement "
                    f"{index}/{len(selected)}..."
                )

                try:

                    driver.get(href)

                    if access_problem():
                        print("Access restriction detected.")
                        break

                    info = listing_info(driver.current_url)

                    if not info or info[0] != listing_id:
                        print("Unexpected redirect. Stopping.")
                        break

                    heading = wait.until(
                        EC.visibility_of_element_located(
                            (By.TAG_NAME, "h1")
                        )
                    )

                    def get_criteria_page(d):

                        text = d.find_element(
                            By.TAG_NAME, "body"
                        ).text

                        return text if parse_criteria(text) else False

                    text = wait.until(get_criteria_page)

                    attrs = parse_criteria(text)

                    price = parse_price(
                        text, heading.text
                    )

                    consecutive_timeouts = 0

                    # Required features

                    missing = []

                    if not price:
                        missing.append("price")

                    if not attrs.get("brand"):
                        missing.append("brand")

                    if not attrs.get("model"):
                        missing.append("model")

                    if missing:
                        skipped += 1

                        print(f"Skipped: missing {', '.join(missing)}")
                        print(f"Listing ID: {listing_id}")

                        continue

                    row = {

                        "listing_id": listing_id,

                        "scraped_at_utc":
                            datetime.now(
                                timezone.utc
                            ).isoformat(),

                        "region":
                            info[1] or listing_info(href)[1],

                        "price_raw_tnd": price
                    }

                    row.update(attrs)

                    writer.writerow(row)

                    file.flush()

                    existing_ids.add(listing_id)

                    saved += 1

                    print(
                        f"SAVED: "
                        f"{attrs.get('brand', '')} "
                        f"{attrs.get('model', '')} "
                        f"| {price} TND"
                    )

                    print(
                        f"Dataset progress: "
                        f"{len(existing_ids)}/{args.limit}"
                    )

                    if len(existing_ids) >= args.limit:
                        break

                except TimeoutException:

                    skipped += 1
                    consecutive_timeouts += 1

                    print("Advertisement loading timeout.")

                    try:

                        if access_problem():
                            print("Access restriction. Stopping.")
                            break

                        current = listing_info(driver.current_url)

                        headings = driver.find_elements(
                            By.TAG_NAME, "h1"
                        )

                        if (
                            not current
                            or current[0] != listing_id
                            or not headings
                        ):
                            print("Page could not be verified.")
                            break

                    except WebDriverException:

                        print("Browser state unavailable.")
                        break

                    if consecutive_timeouts >= 2:

                        print("Repeated timeouts. Stopping.")

                        break

                    print("Skipping slow advertisement.")

                    continue

                except WebDriverException as exc:

                    print(
                        f"Browser error: "
                        f"{type(exc).__name__}"
                    )

                    break

    except KeyboardInterrupt:

        print("\nScraping interrupted by user.")
        print("Previously saved data is preserved.")

    except (TimeoutException, WebDriverException) as exc:

        print(
            f"Browser or access problem: "
            f"{type(exc).__name__}"
        )

    finally:

        driver.quit()

        print("\n" + "=" * 50)
        print("FINAL SCRAPING REPORT")
        print("=" * 50)

        print(f"Previous advertisements: {initial_count}")
        print(f"New advertisements: {saved}")
        print(f"Skipped advertisements: {skipped}")
        print(f"Total unique IDs: {len(existing_ids)}")
        print(f"Output: {args.output}")

        print("=" * 50)


if __name__ == "__main__":
    main()