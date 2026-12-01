"""Live sources for questions that need a current value."""

from datetime import date
from decimal import Decimal, InvalidOperation
from html import unescape
import json
import re
from urllib.request import Request, urlopen

from .documents import Passage


CURRENCIES = {"usd": "USD", "us dollar": "USD", "dollar": "USD", "inr": "INR",
              "indian rupee": "INR", "rupee": "INR", "eur": "EUR", "euro": "EUR",
              "gbp": "GBP", "british pound": "GBP", "pound": "GBP",
              "canadian dollar": "CAD", "australian dollar": "AUD"}
UNIT = "(?:" + "|".join(sorted(CURRENCIES, key=len, reverse=True)) + ")"
CONVERSION = re.compile(
    rf"(?:convert |how much is )?(?P<amount>\d+(?:\.\d+)?)\s*(?P<base>{UNIT})s?\s+"
    rf"(?:is how (?:much|many)|in|to|equals?|is worth)(?: in)?\s+(?P<target>{UNIT})s?(?: today)?[?!.]*",
    re.I,
)
INDIAN_PM = re.compile(r"who is (?:the )?(?:current )?(?:prime (?:minister|misister)|pm) of india(?: today)?[?!.]*", re.I)


def lookup(question):
    """Return a sourced answer, None for other intents, or an explicit lookup error."""
    conversion = CONVERSION.fullmatch(question)
    if conversion:
        base = CURRENCIES[conversion["base"].lower()]
        target = CURRENCIES[conversion["target"].lower()]
        url = f"https://api.frankfurter.dev/v1/latest?base={base}&symbols={target}"
        if base == target:
            return None
        try:
            with urlopen(url, timeout=12) as response:
                data = json.load(response, parse_float=Decimal)
            rate = Decimal(data["rates"][target])
            day = date.fromisoformat(data["date"])
            if data["base"] != base or not rate.is_finite() or rate <= 0 or not 0 <= (date.today() - day).days <= 7:
                raise ValueError("Invalid or stale rate")
            amount = Decimal(conversion["amount"])
            value = f"{amount} {base} ≈ {amount * rate:,.2f} {target} (reference rate for {day})."
        except (OSError, KeyError, TypeError, ValueError, InvalidOperation) as error:
            raise RuntimeError(f"Could not verify a recent {base}/{target} reference rate.") from error
        return Passage(value, "Frankfurter exchange rates", url)
    if INDIAN_PM.fullmatch(question):
        url = "https://www.pmindia.gov.in/en/"
        try:
            with urlopen(Request(url, headers={"User-Agent": "DocumentCRAG/1.0"}), timeout=12) as response:
                html = response.read().decode("utf-8", errors="replace")
            plain = " ".join(unescape(re.sub(r"<[^>]*>", " ", html)).split())
            profile = re.split(r"PM['’]s Profile", plain, flags=re.I)[-1]
            match = re.search(r"(?:Shri |Smt\.? |Dr\.? )?([A-Z][\w'-]+(?: [A-Z][\w'-]+){1,5}) was sworn[- ]in as India['’]s Prime Minister", profile)
            if not match:
                raise ValueError("Profile did not identify the officeholder")
        except (OSError, ValueError) as error:
            raise RuntimeError("Could not verify the current prime minister from PM India.") from error
        return Passage(f"{match[1]} is the Prime Minister of India.", "PM India — PM’s Profile", url)
    return None
