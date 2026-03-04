import os
import asyncio
import json
from typing import Any, Dict

from dotenv import load_dotenv
from bs4 import BeautifulSoup
from openai import OpenAI
from playwright.async_api import async_playwright

load_dotenv()

MODEL_NAME = "gpt-5-nano"
START_URL = "https://www.bbc.co.uk/weather"
CITY = "Venice"

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "svg", "path"]):
        tag.decompose()
    # Include aria-labels and alt text, as BBC often stores temps there.
    extras = []
    for el in soup.find_all(attrs={"aria-label": True}):
        extras.append(el.get("aria-label", ""))
    for el in soup.find_all(attrs={"alt": True}):
        extras.append(el.get("alt", ""))
    text = soup.get_text(separator=" ", strip=True)
    combined = " ".join([text] + extras)
    return " ".join(combined.split())


async def accept_cookies(page) -> None:
    # Try common BBC cookie buttons; ignore if not present.
    selectors = [
        "button:has-text('Accept additional cookies')",
        "button:has-text('Yes, I agree')",
    ]
    for sel in selectors:
        try:
            btn = page.locator(sel).first
            if await btn.is_visible():
                await btn.click(timeout=2000)
                await page.wait_for_timeout(500)
                return
        except Exception:
            continue


async def search_city(page) -> None:
    # Open search panel if needed
    try:
        search_input = page.locator("#ls-c-search__input-label, input[type='search']").first
        if not await search_input.is_visible():
            await page.locator(
                ".ls-c-search__button, button[aria-label*='Search'], button[aria-label*='search']"
            ).first.click(timeout=2000)
    except Exception:
        pass

    # Fill search input
    await page.wait_for_selector("#ls-c-search__input-label, input[type='search']", timeout=5000)
    try:
        await page.fill("#ls-c-search__input-label", CITY)
    except Exception:
        await page.locator("input[type='search']").first.fill(CITY)

    # Click first suggestion if available, else submit
    try:
        suggestion = page.locator(
            ".ls-c-search__results a, ul[role='listbox'] li, .ls-c-search__results li a"
        ).first
        await suggestion.click(timeout=3000)
    except Exception:
        try:
            await page.locator(".ls-c-search__submit, button[type='submit']").first.click(timeout=2000)
        except Exception:
            await page.keyboard.press("Enter")


async def extract_forecast(page) -> Dict[str, Any]:
    # Wait until temperatures are rendered (look for degree symbol)
    try:
        await page.wait_for_function(
            "() => document.body && document.body.innerText.includes('°')",
            timeout=10000,
        )
    except Exception:
        pass

    # Pull forecast card text directly from the DOM to avoid missing data
    cards = await page.evaluate(
        r"""
        () => {
            const selectors = [
                '.wr-day',
                '[data-testid*="forecast"]',
                '[data-testid*="daily"]',
                'li',
                'article',
                'section'
            ];

            const seen = new Set();
            const results = [];

            const pushIfValid = (el) => {
                if (!el || seen.has(el)) return;
                const text = (el.innerText || '').replace(/\s+/g, ' ').trim();
                if (!text) return;
                if (!text.includes('°') && !text.match(/High|Low|Maximum|Minimum/i)) return;
                seen.add(el);
                results.push({ text });
            };

            for (const sel of selectors) {
                document.querySelectorAll(sel).forEach(pushIfValid);
            }

            return results.slice(0, 12);
        }
        """
    )

    print("Cards:", json.dumps(cards, indent=2))
    cards_json = json.dumps(cards)
    prompt = (
        "You are given an array of text snippets extracted from BBC Weather forecast cards. "
        "Use these to extract the next 3 days of forecast for Venice. "
        "Return JSON with a 'forecast' array of 3 items. Each item has: day, condition, high, low. "
        "High/low should include the degree symbol if present. If a value is missing, use an empty string.\n\n"
        f"Cards: {cards_json}"
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You extract structured data from web page text."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    usage = response.usage
    data = json.loads(content)
    return {
        "data": data,
        "usage": {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        },
    }


async def main() -> None:
    async with async_playwright() as p:
        browser = await p.chromium.connect("ws://localhost:3000")
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/129.0.0.0 Safari/537.36"
            ),
            locale="en-GB",
            timezone_id="Europe/London",
        )
        page = await context.new_page()

        await page.goto(START_URL, wait_until="domcontentloaded")
        await accept_cookies(page)
        await search_city(page)
        await page.wait_for_load_state("domcontentloaded")
        await page.wait_for_timeout(1000)

        result = await extract_forecast(page)
        print("Forecast:", json.dumps(result["data"], indent=2))
        print("Token usage:", result["usage"])

        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
