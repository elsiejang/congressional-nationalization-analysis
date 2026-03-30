#!/usr/bin/env python3
"""
Congressional Nationalization Discourse Pipeline (v2)
=====================================================

Searches for mentions of nationalization of private industry in:
  1. Bill text and summaries (via Congress.gov API + GovInfo search)
  2. Congressional Record floor speeches (via GovInfo search API)
  3. Committee hearing materials (via congress.gov website search)

Then uses Claude to classify each result by context, industry, stance,
and whether it represents a genuine policy proposal vs. rhetorical usage.

RESEARCH QUESTION:
  How often has Congress discussed the nationalization of private companies
  or industries? Is the language in the Hawley-Blumenthal AI Risk Evaluation
  Act (S.2938) and the Blackburn TRUMP AMERICA AI Act genuinely novel, or
  does it have precedent?

SETUP:
  1. Get a free API key at: https://api.congress.gov/sign-up/
     (same key works for GovInfo: https://api.data.gov/signup/)
  2. Get a Claude API key at: https://console.anthropic.com/
  3. Set environment variables:
       export CONGRESS_API_KEY="your_key"
       export ANTHROPIC_API_KEY="your_key"
  4. pip install requests anthropic

USAGE:
  # Quick test: search just bills for "nationalization", classify 5
  python congress_nationalization_v2.py --source bills --max-classify 5

  # Full run: all sources, all terms
  python congress_nationalization_v2.py

  # Just Congressional Record speeches
  python congress_nationalization_v2.py --source congressional-record

  # Analyze existing results
  python congress_nationalization_v2.py --analyze
"""

import os
import sys
import json
import time
import csv
import re
import html
import requests
from datetime import datetime
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONGRESS_API_KEY = os.environ.get("CONGRESS_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

CONGRESS_API_BASE = "https://api.congress.gov/v3"
GOVINFO_API_BASE = "https://api.govinfo.gov"

# Focused search terms. These target actual nationalization of companies/
# industries, not just general government regulation.
# Grouped by specificity to allow tiered searching.
SEARCH_TERMS_CORE = [
    '"nationalization"',
    '"nationalize"',
    '"nationalizing"',
    '"government takeover"',
]

SEARCH_TERMS_EXTENDED = [
    '"public ownership" AND industry',
    '"state ownership" AND company',
    '"government ownership" AND company',
    '"seize" AND "private" AND "company"',
    '"government-run" AND industry',
    '"commandeer" AND "private sector"',
]

# Terms to EXCLUDE in post-processing (these often produce false positives)
EXCLUDE_PATTERNS = [
    r"eminent domain.*(?:property|land|real estate)",  # property-specific eminent domain
    r"national(?:ize|ization) the debt",               # different meaning
    r"de-?nationalization",                             # opposite meaning
    r"renationalization",                               # re-nationalization (foreign context)
]

# Rate limiting
API_DELAY = 0.75        # seconds between API calls
CLAUDE_API_DELAY = 1.0  # seconds between Claude calls

# Output
OUTPUT_DIR = Path("output")
OUTPUT_CSV = OUTPUT_DIR / "nationalization_discourse.csv"
OUTPUT_JSON = OUTPUT_DIR / "nationalization_discourse.json"
RAW_DIR = OUTPUT_DIR / "raw"

# ---------------------------------------------------------------------------
# GovInfo Search API (full-text search for bills AND Congressional Record)
# ---------------------------------------------------------------------------

def govinfo_search(
    query: str,
    collection: str = "BILLS",
    page_size: int = 1000,
    max_pages: int = 50,
    date_range: tuple = None,
) -> list:
    """
    Full-text search via the GovInfo Search API.

    Args:
        query: Search query string (supports Lucene-style syntax)
        collection: GovInfo collection code. Key ones:
            BILLS  - Congressional bill text
            CREC   - Congressional Record (daily edition, 1994+)
            CRECB  - Congressional Record (bound edition, older)
            CHRG   - Congressional hearings
            CRPT   - Congressional reports
        page_size: Results per page (max 1000)
        max_pages: Maximum pages to fetch
        date_range: Optional (start_date, end_date) as "YYYY-MM-DD" strings

    Returns list of result dicts.
    """
    url = f"{GOVINFO_API_BASE}/search"
    results = []
    offset_mark = "*"

    # Build the query with collection filter
    full_query = f"collection:({collection}) AND ({query})"

    if date_range:
        start, end = date_range
        full_query += f" AND publishdate:[{start} TO {end}]"

    print(f"  GovInfo search: {full_query[:100]}...")

    for page in range(max_pages):
        payload = {
            "query": full_query,
            "pageSize": str(page_size),
            "offsetMark": offset_mark,
            "sorts": [
                {"field": "relevancy", "sortOrder": "DESC"}
            ],
        }

        try:
            resp = requests.post(
                url,
                json=payload,
                params={"api_key": CONGRESS_API_KEY},
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, json.JSONDecodeError) as e:
            print(f"    Error on page {page + 1}: {e}")
            break

        page_results = data.get("results", [])
        if not page_results:
            break

        results.extend(page_results)

        total = data.get("count", 0)
        print(f"    Page {page + 1}: got {len(page_results)} results "
              f"({len(results)}/{total} total)")

        # Get next page offset
        next_offset = data.get("nextOffsetMark")
        if not next_offset or next_offset == offset_mark:
            break
        offset_mark = next_offset

        time.sleep(API_DELAY)

    return results


def fetch_govinfo_content(package_id: str, granule_id: str = None) -> str:
    """
    Fetch the text content of a GovInfo document.
    Returns the HTML or text content.
    """
    if granule_id:
        url = f"{GOVINFO_API_BASE}/packages/{package_id}/granules/{granule_id}/htm"
    else:
        url = f"{GOVINFO_API_BASE}/packages/{package_id}/htm"

    params = {"api_key": CONGRESS_API_KEY}

    try:
        resp = requests.get(url, params=params, timeout=30)
        if resp.status_code == 200:
            return resp.text
        # Fall back to summary/MODS
        url_mods = f"{GOVINFO_API_BASE}/packages/{package_id}/summary"
        resp = requests.get(url_mods, params=params, timeout=30)
        resp.raise_for_status()
        return json.dumps(resp.json(), indent=2)
    except requests.RequestException as e:
        print(f"    Could not fetch content for {package_id}: {e}")
        return ""


# ---------------------------------------------------------------------------
# Congress.gov website search (full-text, all collections)
# ---------------------------------------------------------------------------

def search_congress_gov(
    query: str,
    source: str = "legislation",
    max_pages: int = 5,
) -> list:
    """
    Search congress.gov website for legislation or Congressional Record entries.

    Args:
        query: Search query
        source: "legislation", "congrecord", "committee-materials", or "all-congresses"
        max_pages: Max result pages to fetch

    Returns list of result dicts extracted from HTML.
    """
    results = []
    headers = {
        "User-Agent": "NationalizationResearch/2.0 (academic research)"
    }

    for page in range(1, max_pages + 1):
        url = "https://www.congress.gov/search"
        params = {
            "q": json.dumps({"source": source, "search": query}),
            "pageSize": 100,
            "page": page,
        }

        try:
            resp = requests.get(url, params=params, headers=headers, timeout=30)
            resp.raise_for_status()
            page_text = resp.text
        except requests.RequestException as e:
            print(f"    Error on page {page}: {e}")
            break

        if source == "legislation":
            # Extract bill links and titles
            bill_pattern = r'<a[^>]*href="(/bill/[^"]+)"[^>]*>([^<]+)</a>'
            matches = re.findall(bill_pattern, page_text)

            if not matches:
                # Try alternate pattern
                bill_pattern2 = r'/bill/(\d+)(?:st|nd|rd|th)-congress/([\w-]+)/(\d+)'
                matches2 = re.findall(bill_pattern2, page_text)
                for congress, bill_slug, number in matches2:
                    results.append({
                        "source": "congress.gov",
                        "type": "legislation",
                        "congress": int(congress),
                        "bill_slug": bill_slug,
                        "bill_number": int(number),
                        "url": f"https://www.congress.gov/bill/{congress}th-congress/{bill_slug}/{number}",
                        "search_term": query,
                    })
            else:
                for href, title in matches:
                    results.append({
                        "source": "congress.gov",
                        "type": "legislation",
                        "url": f"https://www.congress.gov{href}",
                        "title": html.unescape(title.strip()),
                        "search_term": query,
                    })

        elif source == "congrecord":
            # Extract Congressional Record entries
            cr_pattern = r'/congressional-record/[^"]*volume-(\d+)/[^"]*page-([^"]+)'
            matches = re.findall(cr_pattern, page_text)
            for volume, page_ref in matches:
                results.append({
                    "source": "congress.gov",
                    "type": "congressional_record",
                    "volume": int(volume),
                    "page": page_ref,
                    "search_term": query,
                })

        if not matches and (source == "legislation" and not matches2 if source == "legislation" else True):
            print(f"    No more results on page {page}")
            break

        print(f"    Page {page}: {len(results)} cumulative results")
        time.sleep(API_DELAY)

    return results


# ---------------------------------------------------------------------------
# Congress.gov API helpers
# ---------------------------------------------------------------------------

def fetch_bill_details(congress: int, bill_type: str, bill_number: int) -> dict:
    """Fetch full bill details from the Congress.gov API."""
    url = f"{CONGRESS_API_BASE}/bill/{congress}/{bill_type}/{bill_number}"
    params = {"api_key": CONGRESS_API_KEY, "format": "json"}
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json().get("bill", {})
    except (requests.RequestException, json.JSONDecodeError) as e:
        print(f"    Error fetching {congress}/{bill_type}/{bill_number}: {e}")
        return {}


def fetch_bill_summary(congress: int, bill_type: str, bill_number: int) -> str:
    """Fetch the CRS summary for a bill."""
    url = f"{CONGRESS_API_BASE}/bill/{congress}/{bill_type}/{bill_number}/summaries"
    params = {"api_key": CONGRESS_API_KEY, "format": "json"}
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        summaries = resp.json().get("summaries", [])
        if summaries:
            return summaries[-1].get("text", "")
        return ""
    except (requests.RequestException, json.JSONDecodeError) as e:
        return ""


# ---------------------------------------------------------------------------
# Claude classification
# ---------------------------------------------------------------------------

def classify_with_claude(record: dict) -> dict:
    """
    Classify a congressional record (bill or speech) using Claude.

    The classification is specifically tuned to the Overton window question:
    is this a genuine policy proposal involving nationalization of private
    industry, or is the term used rhetorically, in passing, or in a
    different context?
    """
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # Build context from whatever fields we have
    title = record.get("title", "Unknown")
    source_type = record.get("type", "unknown")
    text_content = record.get("text_content", record.get("summary", ""))
    search_term = record.get("search_term", "nationalization")
    url = record.get("url", record.get("congress_gov_url", ""))
    date_str = record.get("date", record.get("action_date", "unknown"))
    sponsor = record.get("sponsor", "unknown")

    prompt = f"""You are analyzing U.S. congressional documents to track how the concept of
nationalization of private companies or industries has appeared in American
legislative discourse over time.

CONTEXT: The Hawley-Blumenthal AI Risk Evaluation Act (S.2938, Sept 2025) and
the Blackburn TRUMP AMERICA AI Act (March 2026) contain language directing the
DOE to develop "proposed options for regulatory or governmental oversight,
including potential nationalization or other strategic measures" for AI labs.
We are investigating whether this kind of language has precedent in prior
legislation or congressional debate.

DOCUMENT TO ANALYZE:
- Type: {source_type}
- Title/Description: {title}
- Date: {date_str}
- Sponsor/Speaker: {sponsor}
- Search term matched: "{search_term}"
- URL: {url}

TEXT (excerpt):
{text_content[:4000]}

Respond ONLY with a JSON object (no markdown, no backticks) containing:
{{
  "usage_type": "policy_proposal | rhetorical | opposition_framing | foreign_context | historical_reference | procedural | other",
  "usage_description": "1-2 sentence description of how nationalization is mentioned and in what context",
  "industry_sector": "the industry or sector discussed (healthcare, energy, finance, telecom, technology, defense, transportation, banking, housing, general, AI, other, N/A)",
  "is_domestic_proposal": true/false (is this proposing or seriously discussing nationalization of a U.S. domestic company or industry?),
  "policy_direction": "pro_nationalization | anti_nationalization | neutral_discussion | conditional | N/A",
  "overton_significance": "high | medium | low (how significant is this for the Overton window on nationalization?)",
  "overton_explanation": "1 sentence explaining the Overton window significance rating",
  "era_context": "brief note on the political/economic context of the time if relevant",
  "comparable_to_ai_bills": true/false (is this comparable in seriousness/specificity to the Hawley or Blackburn AI nationalization language?),
  "date": "{date_str}",
  "relevance_score": 1-5 (5 = directly proposes or seriously discusses nationalizing a private U.S. industry; 1 = tangential mention)
}}"""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}],
        )
        result_text = response.content[0].text.strip()
        # Clean markdown fences
        if result_text.startswith("```"):
            result_text = result_text.split("\n", 1)[1]
        if result_text.endswith("```"):
            result_text = result_text.rsplit("```", 1)[0]
        return json.loads(result_text.strip())

    except json.JSONDecodeError as e:
        print(f"    JSON parse error: {e}")
        return {"error": str(e)}
    except Exception as e:
        print(f"    Claude error: {e}")
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Post-processing filters
# ---------------------------------------------------------------------------

def is_false_positive(text: str) -> bool:
    """Check if a result is likely a false positive based on context."""
    text_lower = text.lower()
    for pattern in EXCLUDE_PATTERNS:
        if re.search(pattern, text_lower):
            return True
    return False


def extract_snippet(text: str, search_term: str, context_chars: int = 500) -> str:
    """Extract a snippet around the search term match."""
    # Remove HTML tags for cleaner snippets
    clean = re.sub(r'<[^>]+>', ' ', text)
    clean = re.sub(r'\s+', ' ', clean).strip()

    # Find the search term (without quotes)
    term = search_term.strip('"')
    idx = clean.lower().find(term.lower())
    if idx == -1:
        return clean[:context_chars * 2]

    start = max(0, idx - context_chars)
    end = min(len(clean), idx + len(term) + context_chars)

    snippet = clean[start:end]
    if start > 0:
        snippet = "..." + snippet
    if end < len(clean):
        snippet = snippet + "..."

    return snippet


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    sources: list = None,
    search_terms: list = None,
    max_classify: int = None,
    date_range: tuple = None,
):
    """
    Run the full pipeline.

    Args:
        sources: List of sources to search. Options:
            "bills" - Bill text via GovInfo
            "congressional-record" - Floor speeches via GovInfo
            "hearings" - Committee hearings via GovInfo
            "legislation-website" - Congress.gov legislation search
            "congrecord-website" - Congress.gov Congressional Record search
        search_terms: List of search terms (default: core + extended)
        max_classify: Max results to classify with Claude
        date_range: Optional (start, end) date strings
    """
    if not CONGRESS_API_KEY:
        print("ERROR: Set CONGRESS_API_KEY environment variable.")
        print("Sign up at: https://api.congress.gov/sign-up/")
        print("(Same key works for GovInfo)")
        sys.exit(1)

    if sources is None:
        sources = ["bills", "congressional-record"]
    if search_terms is None:
        search_terms = SEARCH_TERMS_CORE + SEARCH_TERMS_EXTENDED

    OUTPUT_DIR.mkdir(exist_ok=True)
    RAW_DIR.mkdir(exist_ok=True)

    # ==== PHASE 1: Search ====
    print("=" * 70)
    print("PHASE 1: Searching for nationalization mentions")
    print("=" * 70)

    all_results = []  # list of dicts
    seen_ids = set()

    for term in search_terms:
        print(f"\n--- Search term: {term} ---")

        for source in sources:
            print(f"\n  Source: {source}")

            if source == "bills":
                raw = govinfo_search(term, collection="BILLS",
                                     date_range=date_range)
                for item in raw:
                    doc_id = item.get("packageId", "")
                    if doc_id and doc_id not in seen_ids:
                        seen_ids.add(doc_id)
                        all_results.append({
                            "id": doc_id,
                            "type": "bill",
                            "title": item.get("title", ""),
                            "date": item.get("dateIssued", ""),
                            "url": f"https://www.govinfo.gov/app/details/{doc_id}",
                            "package_id": doc_id,
                            "search_term": term,
                            "source_api": "govinfo",
                            "collection": "BILLS",
                        })

            elif source == "congressional-record":
                raw = govinfo_search(term, collection="CREC",
                                     date_range=date_range)
                for item in raw:
                    doc_id = item.get("granuleId", item.get("packageId", ""))
                    if doc_id and doc_id not in seen_ids:
                        seen_ids.add(doc_id)
                        all_results.append({
                            "id": doc_id,
                            "type": "congressional_record",
                            "title": item.get("title", ""),
                            "date": item.get("dateIssued", ""),
                            "url": f"https://www.govinfo.gov/app/details/{item.get('packageId', '')}",
                            "package_id": item.get("packageId", ""),
                            "granule_id": item.get("granuleId"),
                            "search_term": term,
                            "source_api": "govinfo",
                            "collection": "CREC",
                        })

            elif source == "hearings":
                raw = govinfo_search(term, collection="CHRG",
                                     date_range=date_range)
                for item in raw:
                    doc_id = item.get("packageId", "")
                    if doc_id and doc_id not in seen_ids:
                        seen_ids.add(doc_id)
                        all_results.append({
                            "id": doc_id,
                            "type": "hearing",
                            "title": item.get("title", ""),
                            "date": item.get("dateIssued", ""),
                            "url": f"https://www.govinfo.gov/app/details/{doc_id}",
                            "package_id": doc_id,
                            "search_term": term,
                            "source_api": "govinfo",
                            "collection": "CHRG",
                        })

            elif source == "legislation-website":
                raw = search_congress_gov(term.strip('"'), source="legislation")
                for item in raw:
                    uid = item.get("url", str(item))
                    if uid not in seen_ids:
                        seen_ids.add(uid)
                        item["id"] = uid
                        item["source_api"] = "congress.gov"
                        all_results.append(item)

            elif source == "congrecord-website":
                raw = search_congress_gov(term.strip('"'), source="congrecord")
                for item in raw:
                    uid = f"cr-{item.get('volume', '')}-{item.get('page', '')}"
                    if uid not in seen_ids:
                        seen_ids.add(uid)
                        item["id"] = uid
                        item["source_api"] = "congress.gov"
                        all_results.append(item)

    print(f"\n\nTotal unique results found: {len(all_results)}")

    # Save search results
    search_file = OUTPUT_DIR / "search_results.json"
    with open(search_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved to {search_file}")

    # ==== PHASE 2: Fetch content and extract snippets ====
    print("\n" + "=" * 70)
    print("PHASE 2: Fetching document content and extracting snippets")
    print("=" * 70)

    for i, result in enumerate(all_results):
        if result.get("source_api") == "govinfo":
            pkg = result.get("package_id", "")
            gran = result.get("granule_id")

            print(f"  [{i+1}/{len(all_results)}] Fetching {pkg}...")
            content = fetch_govinfo_content(pkg, gran)
            time.sleep(API_DELAY)

            if content:
                result["text_content"] = extract_snippet(
                    content, result.get("search_term", "nationalization")
                )
                result["full_text_length"] = len(content)

                # Filter false positives
                if is_false_positive(content):
                    result["likely_false_positive"] = True
                    print(f"    Flagged as likely false positive")

    # Also try to enrich bill results with Congress.gov API data
    for result in all_results:
        if result.get("type") == "bill" and result.get("package_id", ""):
            # Try to parse congress/type/number from package ID
            # Format: BILLS-119s2938is
            match = re.match(
                r'BILLS-(\d+)(hr|s|hjres|sjres|hconres|sconres|hres|sres)(\d+)',
                result["package_id"]
            )
            if match:
                congress = int(match.group(1))
                bill_type = match.group(2)
                bill_number = int(match.group(3))
                result["congress"] = congress
                result["bill_type"] = bill_type
                result["bill_number"] = bill_number

                # Fetch summary from Congress.gov API
                summary = fetch_bill_summary(congress, bill_type, bill_number)
                if summary:
                    result["summary"] = summary
                time.sleep(API_DELAY)

                # Fetch details
                details = fetch_bill_details(congress, bill_type, bill_number)
                if details:
                    result["title"] = details.get("title", result.get("title", ""))
                    sponsors = details.get("sponsors", [])
                    if sponsors:
                        s = sponsors[0]
                        result["sponsor"] = (
                            f"{s.get('firstName', '')} {s.get('lastName', '')} "
                            f"({s.get('party', '')}-{s.get('state', '')})"
                        )
                    action = details.get("latestAction", {})
                    result["action_date"] = action.get("actionDate", "")
                    result["action_text"] = action.get("text", "")
                time.sleep(API_DELAY)

    # Save enriched results
    enriched_file = OUTPUT_DIR / "enriched_results.json"
    with open(enriched_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved enriched results to {enriched_file}")

    # ==== PHASE 3: Classify with Claude ====
    print("\n" + "=" * 70)
    print("PHASE 3: Classifying with Claude")
    print("=" * 70)

    if not ANTHROPIC_API_KEY:
        print("WARNING: ANTHROPIC_API_KEY not set. Skipping classification.")
        classified = all_results
    else:
        # Filter out likely false positives before classification
        to_classify = [r for r in all_results if not r.get("likely_false_positive")]
        if max_classify is not None:
            to_classify = to_classify[:max_classify]
            print(f"Classifying {len(to_classify)} of {len(all_results)} results")

        for i, result in enumerate(to_classify):
            title_preview = result.get("title", "Unknown")[:70]
            print(f"\n  [{i+1}/{len(to_classify)}] {title_preview}...")

            classification = classify_with_claude(result)
            result["classification"] = classification
            time.sleep(CLAUDE_API_DELAY)

            if "error" not in classification:
                print(f"    Usage: {classification.get('usage_type', '?')}")
                print(f"    Sector: {classification.get('industry_sector', '?')}")
                print(f"    Overton: {classification.get('overton_significance', '?')}")
                print(f"    Comparable to AI bills: {classification.get('comparable_to_ai_bills', '?')}")

        classified = all_results

    # ==== PHASE 4: Export ====
    print("\n" + "=" * 70)
    print("PHASE 4: Exporting results")
    print("=" * 70)

    export_results(classified)

    # Print summary
    print_summary(classified)

    return classified


def export_results(results: list):
    """Export results to CSV and JSON."""

    # JSON (full data, minus raw text content for size)
    export_records = []
    for r in results:
        record = {
            "id": r.get("id"),
            "type": r.get("type"),
            "title": r.get("title"),
            "date": r.get("date", r.get("action_date", "")),
            "sponsor": r.get("sponsor", ""),
            "url": r.get("url", ""),
            "search_term": r.get("search_term", ""),
            "text_snippet": r.get("text_content", "")[:500],
            "likely_false_positive": r.get("likely_false_positive", False),
        }
        if "classification" in r:
            record.update(r["classification"])
        if "congress" in r:
            record["congress"] = r["congress"]
            record["bill_type"] = r.get("bill_type", "")
            record["bill_number"] = r.get("bill_number", "")
        export_records.append(record)

    with open(OUTPUT_JSON, "w") as f:
        json.dump(export_records, f, indent=2, default=str)

    # CSV
    fieldnames = [
        "id", "type", "title", "date", "sponsor", "url", "search_term",
        "usage_type", "usage_description", "industry_sector",
        "is_domestic_proposal", "policy_direction", "overton_significance",
        "overton_explanation", "comparable_to_ai_bills", "relevance_score",
        "likely_false_positive",
    ]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in export_records:
            writer.writerow(r)

    print(f"  Exported {len(results)} results")
    print(f"    JSON: {OUTPUT_JSON}")
    print(f"    CSV:  {OUTPUT_CSV}")


def print_summary(results: list):
    """Print a summary of findings."""
    classified = [r for r in results if "classification" in r]

    if not classified:
        print(f"\n{len(results)} results found but none classified yet.")
        print("Run with ANTHROPIC_API_KEY set to classify.")
        return

    print(f"\n{'=' * 70}")
    print("SUMMARY OF FINDINGS")
    print(f"{'=' * 70}")
    print(f"\nTotal results: {len(results)}")
    print(f"Classified: {len(classified)}")
    print(f"Likely false positives: {sum(1 for r in results if r.get('likely_false_positive'))}")

    # By usage type
    usage_counts = {}
    for r in classified:
        c = r["classification"]
        u = c.get("usage_type", "unknown")
        usage_counts[u] = usage_counts.get(u, 0) + 1
    print("\nBy usage type:")
    for usage, count in sorted(usage_counts.items(), key=lambda x: -x[1]):
        print(f"  {usage}: {count}")

    # By Overton significance
    overton_counts = {}
    for r in classified:
        c = r["classification"]
        o = c.get("overton_significance", "unknown")
        overton_counts[o] = overton_counts.get(o, 0) + 1
    print("\nBy Overton window significance:")
    for sig, count in sorted(overton_counts.items(), key=lambda x: -x[1]):
        print(f"  {sig}: {count}")

    # Domestic proposals
    domestic = [r for r in classified
                if r["classification"].get("is_domestic_proposal")]
    print(f"\nGenuine domestic nationalization proposals: {len(domestic)}")
    for r in domestic:
        c = r["classification"]
        print(f"  - [{r.get('date', '?')}] {r.get('title', '?')[:80]}")
        print(f"    Sector: {c.get('industry_sector')}, "
              f"Direction: {c.get('policy_direction')}")
        print(f"    {c.get('usage_description', '')}")

    # Comparable to AI bills
    comparable = [r for r in classified
                  if r["classification"].get("comparable_to_ai_bills")]
    print(f"\nComparable in seriousness to AI nationalization bills: {len(comparable)}")
    for r in comparable:
        c = r["classification"]
        print(f"  - [{r.get('date', '?')}] {r.get('title', '?')[:80]}")
        print(f"    {c.get('usage_description', '')}")

    # High significance items
    high_sig = [r for r in classified
                if r["classification"].get("overton_significance") == "high"]
    print(f"\nHigh Overton significance items: {len(high_sig)}")
    for r in high_sig:
        c = r["classification"]
        print(f"  - [{r.get('date', '?')}] {r.get('title', '?')[:80]}")
        print(f"    {c.get('overton_explanation', '')}")

    # By decade
    decade_counts = {}
    for r in classified:
        date_str = r.get("date", r.get("action_date", ""))
        if date_str and len(date_str) >= 4:
            try:
                year = int(date_str[:4])
                decade = f"{(year // 10) * 10}s"
                decade_counts[decade] = decade_counts.get(decade, 0) + 1
            except ValueError:
                pass
    if decade_counts:
        print("\nResults by decade:")
        for decade, count in sorted(decade_counts.items()):
            print(f"  {decade}: {count}")


# ---------------------------------------------------------------------------
# Analysis of existing results
# ---------------------------------------------------------------------------

def analyze_results(json_path: str = None):
    """Load and analyze existing results."""
    if json_path is None:
        json_path = str(OUTPUT_JSON)

    with open(json_path) as f:
        results = json.load(f)

    # Wrap results so they look like classified pipeline output
    wrapped = []
    for r in results:
        record = dict(r)
        # If classification fields are at top level, wrap them
        if "usage_type" in r:
            record["classification"] = {
                k: r[k] for k in [
                    "usage_type", "usage_description", "industry_sector",
                    "is_domestic_proposal", "policy_direction",
                    "overton_significance", "overton_explanation",
                    "comparable_to_ai_bills", "relevance_score",
                ] if k in r
            }
        wrapped.append(record)

    print_summary(wrapped)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Search congressional records for nationalization discourse"
    )
    parser.add_argument(
        "--source", nargs="+",
        choices=["bills", "congressional-record", "hearings",
                 "legislation-website", "congrecord-website"],
        default=None,
        help="Sources to search (default: bills + congressional-record)"
    )
    parser.add_argument(
        "--terms", choices=["core", "extended", "all"], default="all",
        help="Which search terms to use (default: all)"
    )
    parser.add_argument(
        "--custom-terms", nargs="+", default=None,
        help="Custom search terms (overrides --terms)"
    )
    parser.add_argument(
        "--max-classify", type=int, default=None,
        help="Max results to classify with Claude"
    )
    parser.add_argument(
        "--date-start", type=str, default=None,
        help="Start date YYYY-MM-DD"
    )
    parser.add_argument(
        "--date-end", type=str, default=None,
        help="End date YYYY-MM-DD"
    )
    parser.add_argument(
        "--analyze", type=str, nargs="?", const=str(OUTPUT_JSON),
        help="Analyze existing results"
    )

    args = parser.parse_args()

    if args.analyze:
        analyze_results(args.analyze)
        sys.exit(0)

    # Determine search terms
    if args.custom_terms:
        terms = args.custom_terms
    elif args.terms == "core":
        terms = SEARCH_TERMS_CORE
    elif args.terms == "extended":
        terms = SEARCH_TERMS_EXTENDED
    else:
        terms = SEARCH_TERMS_CORE + SEARCH_TERMS_EXTENDED

    # Determine date range
    date_range = None
    if args.date_start or args.date_end:
        date_range = (
            args.date_start or "1973-01-01",
            args.date_end or "2026-12-31",
        )

    run_pipeline(
        sources=args.source,
        search_terms=terms,
        max_classify=args.max_classify,
        date_range=date_range,
    )
