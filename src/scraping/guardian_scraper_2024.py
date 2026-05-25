import csv
import time
import requests

API_KEY = "f94307a5-95c4-41bc-afdf-ed72afd1368d"
BASE_URL = "https://content.guardianapis.com/search"
NEXT_URL = "https://content.guardianapis.com/content/{id}/next"

OUT_CSV = "guardian_2024_F.csv"

SHOW_FIELDS = "headline,bodyText,byline,thumbnail,wordcount,trailText"

MACRO_QUERY = (
    # Real economy
    'economy OR economic OR growth OR slowdown OR recession OR GDP OR '
    'unemployment OR wages OR productivity OR manufacturing OR PMI OR '
    '"consumer spending" OR housing OR "real estate" OR investment OR exports OR imports OR '
    
    # Inflation & monetary policy
    'inflation OR deflation OR "price pressures" OR "monetary policy" OR '
    '"central bank" OR "interest rates" OR "rate hike" OR "rate cut" OR '
    'tightening OR easing OR liquidity OR "balance sheet" OR '
    
    # Financial markets
    '"financial markets" OR markets OR equities OR stocks OR bonds OR yields OR '
    '"yield curve" OR treasury OR volatility OR VIX OR selloff OR rally OR correction OR '
    
    # Financial stress
    'crisis OR crash OR "financial crisis" OR "banking crisis" OR '
    '"credit markets" OR "credit spreads" OR contagion OR "systemic risk" OR '
    '"liquidity crunch" OR default OR "capital flight" OR '
    
    # Fiscal / trade
    'deficit OR debt OR "fiscal policy" OR stimulus OR "government shutdown" OR '
    '"trade war" OR tariffs'
)

SECTIONS = ["business", "world", "us-news"]

FIELDNAMES = [
    "id", "type", "sectionId", "sectionName",
    "webPublicationDate", "webTitle", "webUrl",
    "headline", "byline", "wordcount", "trailText",
    "bodyText", "thumbnail"
]


def guardian_request(url: str, params: dict, max_retries: int = 5) -> dict:
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            print(f"  [warn] status {r.status_code}, retry {attempt}/{max_retries}...")
        except Exception as e:
            print(f"  [error] {e}, retry {attempt}/{max_retries}...")
        time.sleep(min(2 ** attempt, 30))
    r.raise_for_status()


def extract_row(a: dict) -> dict:
    fields = a.get("fields", {}) or {}
    return {
        "id": a.get("id"),
        "type": a.get("type"),
        "sectionId": a.get("sectionId"),
        "sectionName": a.get("sectionName"),
        "webPublicationDate": a.get("webPublicationDate"),
        "webTitle": a.get("webTitle"),
        "webUrl": a.get("webUrl"),
        "headline": fields.get("headline"),
        "byline": fields.get("byline"),
        "wordcount": fields.get("wordcount"),
        "trailText": fields.get("trailText"),
        "bodyText": fields.get("bodyText"),
        "thumbnail": fields.get("thumbnail"),
    }


def fetch_section(section: str, writer: csv.DictWriter, seen_ids: set) -> int:
    print(f"\n{'='*50}")
    print(f"Fetching section: {section.upper()}")
    print(f"{'='*50}")

    base_params = {
        "q": MACRO_QUERY,
        "section": section,
        "from-date": "2024-01-01",
        "to-date": "2024-12-31",
        "show-fields": SHOW_FIELDS,
        "page-size": 50,
        "order-by": "oldest",   # important for /next pagination
        "api-key": API_KEY,
    }

    # First request
    data = guardian_request(BASE_URL, base_params)
    resp = data["response"]
    total = resp.get("total", 0)
    print(f"  Total articles found: {total}")

    total_written = 0
    page_num = 1
    results = resp.get("results", [])

    while results:
        written = 0
        last_id = None

        for a in results:
            aid = a.get("id")
            last_id = aid  # always track last
            if not aid or aid in seen_ids:
                continue
            writer.writerow(extract_row(a))
            seen_ids.add(aid)
            written += 1
            total_written += 1

        print(f"  Page {page_num} -> +{written} articles (total so far: {total_written})")
        page_num += 1

        # If we got fewer results than page_size, we're done
        if len(results) < 50:
            print(f"  Last page reached.")
            break

        if not last_id:
            break

        # Use /next endpoint for deep pagination
        next_url = f"https://content.guardianapis.com/content/{last_id}/next"
        # Keep same params but remove page-related ones
        next_params = {k: v for k, v in base_params.items()}

        time.sleep(0.2)
        data = guardian_request(next_url, next_params)
        results = data["response"].get("results", [])

    return total_written


def main():
    print("Guardian API - 2024 (World + Business)")
    print(f"Output: {OUT_CSV}\n")

    seen_ids = set()
    grand_total = 0

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()

        for section in SECTIONS:
            count = fetch_section(section, writer, seen_ids)
            grand_total += count

    print(f"\n✅ Done! Total articles saved: {grand_total}")
    print(f"   File: {OUT_CSV}")


if __name__ == "__main__":
    main()