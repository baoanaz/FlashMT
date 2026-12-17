"""Conservative, whole-message normalization for a few trading chat formats."""

from dataclasses import dataclass
import re
import unicodedata

TICKER = r"(?P<ticker>\$?[A-Z]{1,6}(?:[.-][A-Z]{1,2})?)"
PRICE = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
FLAGS = re.ASCII | re.IGNORECASE


@dataclass(frozen=True)
class TradingText:
    english: str
    chinese: str


def clean(text):
    # Match horizontal chat formatting without flattening multiple messages.
    return re.sub(r"[^\S\n\r]+", " ", unicodedata.normalize("NFKC", text)).strip()


def parse_trading_text(text):
    source = clean(text)
    if "\n" in source or "\r" in source:
        return None

    m = re.fullmatch(
        TICKER + r"(?P<lows> LOWS)?[, ]+OUT (?P<pct>[0-9]{1,3}(?:\.[0-9]+)?)%"
        r"[ ,;.、]+(?:STOP AT BE ON REST|SET BREAKEVEN STOP ON REST)\.?", source, FLAGS,
    )
    if m and m["ticker"] == m["ticker"].upper() and 0 < float(m["pct"]) < 100:
        ticker, pct = m["ticker"], m["pct"]
        low_en = "Trading near the lows. " if m["lows"] else ""
        low_zh = "处于低位，" if m["lows"] else "："
        return TradingText(
            f"{low_en}Closed {pct}% of the {ticker} position. "
            "Set the stop loss at the break-even price for the remaining position.",
            f"{ticker}{low_zh}已平掉 {pct}% 的仓位；剩余仓位的止损设在保本价。",
        )

    m = re.fullmatch(TICKER + r" *- *\$(?P<strike>" + PRICE + r") PUTS ODTE (?P<quote>"
                     + PRICE + r") *, *SUPERLOTTOS *[,、] *EXPECT 0\.?", source, FLAGS)
    if m and m["ticker"] == m["ticker"].upper():
        ticker, strike, quote = m["ticker"], m["strike"], m["quote"]
        return TradingText(
            f"{ticker} put options with a strike price of ${strike}, quoted at {quote}. "
            "ODTE, likely expiring today. An extremely risky lottery-like trade; expect it to go to 0.",
            f"{ticker}：行权价 ${strike} 的看跌期权，报价 {quote}，原文 ODTE（疑指当天到期）；"
            "极高风险的彩票型仓位，按可能归零看待（预期值 0）。",
        )

    m = re.fullmatch(TICKER + r" (?P<kind>CALLS|PUTS) \$(?P<strike>" + PRICE
                     + r") \$(?P<quote>" + PRICE + r") (?P<date>[0-9]{1,2}/[0-9]{1,2})"
                     + r" ADDED SL ?(?P<stop>\$?" + PRICE + r")\.?", source, FLAGS)
    if m and m["ticker"] == m["ticker"].upper():
        ticker, strike, quote, date, stop = (m[k] for k in ("ticker", "strike", "quote", "date", "stop"))
        en, zh = ("call", "看涨") if m["kind"].upper() == "CALLS" else ("put", "看跌")
        return TradingText(
            f"Added to the {ticker} {en} option position. The strike price is ${strike} and "
            f"the option price is ${quote}. The expiration date is {date}. The stop loss is {stop}.",
            f"{ticker} {zh}期权已加仓：行权价 ${strike}，期权价格 ${quote}，到期日 {date}，止损价 {stop}。",
        )

    m = re.fullmatch(TICKER + r" (?P<kind>CALLS|PUTS) AT \$(?P<quote>" + PRICE + r")\.?", source, FLAGS)
    if m and m["ticker"] == m["ticker"].upper():
        en, zh = ("call", "看涨") if m["kind"].upper() == "CALLS" else ("put", "看跌")
        return TradingText(f"{m['ticker']} {en} options at an option price of ${m['quote']}.",
                           f"{m['ticker']} {zh}期权，期权价格 ${m['quote']}。")

    m = re.fullmatch(TICKER + r" SETTING UP NEEDS A BREAKOUT[.!]?", source, FLAGS)
    if m and m["ticker"] == m["ticker"].upper():
        return TradingText(f"A setup is forming in {m['ticker']}, but it still needs a breakout.",
                           f"{m['ticker']} 正在形成交易形态，但仍需突破。")
    return None


class UnsupportedTradingText(ValueError):
    """No unambiguous supported format; don't manufacture a trading action."""


def translate_by_rule(text):
    parsed = parse_trading_text(text)
    if parsed is None:
        raise UnsupportedTradingText("no unambiguous supported format")
    return parsed.chinese


def normalize_for_opus(text):
    parsed = parse_trading_text(text)
    if parsed is not None:
        return parsed.english
    source = clean(text)
    # Preserve the ambiguity: "taking more" does not establish the trade side
    # or what the percentage measures. Only expand the explicit contract type.
    return re.sub(r"^" + TICKER + r" (?P<kind>CALL|PUT)S(?= TAKING MORE\b)",
                  lambda m: f"{m['ticker']} {m['kind'].lower()} options", source, count=1, flags=FLAGS)


class EntityProtectionFailed(ValueError):
    """The model changed or duplicated a protected field marker."""


def translate_with_entity_markers(engine, text):
    """Experimental: require every entity marker to survive a model round trip."""
    parsed = parse_trading_text(text)
    if parsed is None:
        raise UnsupportedTradingText("no unambiguous supported format")
    ticker = re.match(TICKER, clean(text))["ticker"]
    entities = re.compile(r"(?<![A-Z0-9])" + re.escape(ticker) + r"(?![A-Z0-9])"
                          + r"|[0-9]{1,2}/[0-9]{1,2}|\$?" + PRICE + r"%?")
    originals = {}

    def protect(match):
        marker = f"QZ{chr(65 + len(originals))}ZQ"
        originals[marker] = match[0]
        return marker

    marked = entities.sub(protect, parsed.english)
    output = engine(marked)
    found = re.findall(r"QZ[A-Z]ZQ", output, re.IGNORECASE | re.ASCII)
    if sorted(value.upper() for value in found) != sorted(originals):
        raise EntityProtectionFailed("not all original field markers survived exactly once")
    return re.sub(r"QZ[A-Z]ZQ", lambda m: originals[m[0].upper()], output,
                  flags=re.IGNORECASE | re.ASCII)
