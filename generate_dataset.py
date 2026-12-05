"""
generate_dataset.py: synthetic data for the LoRA structured-extraction lab.

Writes, under data/:
  payment_{train,val,test}.jsonl   Adapter A: payment messages  -> payment JSON
  address_{train,val,test}.jsonl   Adapter B: delivery messages -> address JSON
  dpo_pairs.jsonl                  preference pairs (prompt, chosen, rejected), used in Section 7
  drift_batch.jsonl                a "new week" of payment inputs whose distribution has shifted (Section 8)

Every record: {"id", "task", "text", "target": {...}, "kind": "standard"|"edge", "tag": "..."}
`target` is the gold JSON. Fields that are NOT in the text are null: the model must learn not to invent them.

Run:  python generate_dataset.py      (deterministic: DATA_SEED = 7)
"""
import json
import os
import random

DATA_SEED = 7
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
OUT = os.path.join(HERE, "data")

# ─────────────────────────────── shared vocab ───────────────────────────────
FIRST = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Sneha", "Arjun", "Kavya", "Rahul", "Meera",
         "Karthik", "Divya", "Siddharth", "Neha", "Aditya", "Pooja", "John", "Emily", "Michael", "Sarah",
         "David", "Olivia", "James", "Sophia", "Liam", "Emma", "Oliver", "Charlotte", "Harry", "Amelia"]
LAST = ["Sharma", "Iyer", "Reddy", "Nair", "Patel", "Gupta", "Rao", "Menon", "Kulkarni", "Singh",
        "Bose", "Das", "Smith", "Johnson", "Brown", "Williams", "Taylor", "Wilson", "Clarke", "Evans"]
MERCHANTS = ["Swiggy", "Zomato", "Amazon", "Flipkart", "BigBasket", "Myntra", "Uber", "Ola", "IRCTC",
             "Airtel", "Jio", "BookMyShow", "Croma", "Netflix", "Spotify", "Apollo Pharmacy",
             "Tata Power", "Starbucks", "Decathlon", "Nykaa"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
MON3 = [m[:3] for m in MONTHS]

# ═════════════════════════════ PAYMENT (Adapter A) ═══════════════════════════
# Schema (all keys always present; null when the text does not say):
#   amount: number   currency: "INR"|"USD"|"EUR"|"GBP"
#   payment_method: "UPI"|"credit_card"|"debit_card"|"net_banking"|"wallet"|"bank_transfer"
#   transaction_id: str|null   payee: str|null   date: "YYYY-MM-DD"|null
#   status: "success"|"failed"|"pending"|"refunded"
PAYMENT_KEYS = ["amount", "currency", "payment_method", "transaction_id", "payee", "date", "status"]

CUR_FMT = {
    "INR": ["Rs. {a}", "Rs {a}", "INR {a}", "₹{a}", "₹ {a}"],
    "USD": ["${a}", "USD {a}", "US$ {a}"],
    "EUR": ["€{a}", "EUR {a}"],
    "GBP": ["£{a}", "GBP {a}"],
}
METHOD_WORDS = {   # bare noun phrases: templates supply the preposition ("by", "using", "via")
    "UPI": ["UPI", "Google Pay UPI", "PhonePe UPI", "BHIM UPI"],
    "credit_card": ["credit card", "credit card ending {d4}", "Visa credit card xx{d4}",
                    "HDFC Credit Card XX{d4}"],
    "debit_card": ["debit card", "debit card ending {d4}", "Debit Card XX{d4}"],
    "net_banking": ["net banking", "NetBanking", "internet banking"],
    "wallet": ["Paytm wallet", "Amazon Pay wallet", "Mobikwik wallet"],
    "bank_transfer": ["NEFT", "IMPS", "bank transfer", "wire transfer"],
}


def rand_amount(cur):
    if cur == "INR":
        v = random.choice([random.randint(49, 999), random.randint(1000, 25000), random.randint(25000, 150000)])
        v = v + random.choice([0, 0, 0.5, 0.99, 0.25])
    else:
        v = round(random.uniform(3, 900), 2)
    return round(v, 2)


def fmt_amount(v, cur):
    # Indian-style or western comma grouping, with/without decimals.
    s = f"{v:,.2f}" if (v != int(v) or random.random() < 0.5) else f"{int(v):,}"
    if random.random() < 0.25:
        s = s.replace(",", "")
    return random.choice(CUR_FMT[cur]).format(a=s)


def rand_date():
    y = random.choice([2025, 2026])
    m = random.randint(1, 12)
    d = random.randint(1, 28)
    iso = f"{y:04d}-{m:02d}-{d:02d}"
    shown = random.choice([
        iso,
        f"{d:02d}-{MON3[m-1]}-{y}",
        f"{MON3[m-1]} {d}, {y}",
        f"{d} {MONTHS[m-1]} {y}",
        f"{d:02d} {MON3[m-1]} {y}",
    ])
    return iso, shown


def rand_txn():
    style = random.random()
    if style < 0.35:
        return "".join(random.choices("0123456789", k=12))            # UPI ref
    if style < 0.7:
        return "TXN" + "".join(random.choices("0123456789ABCDEF", k=10))
    return "PAY-" + "".join(random.choices("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789", k=8))


def method_phrase(method):
    return random.choice(METHOD_WORDS[method]).format(d4="".join(random.choices("0123456789", k=4)))


def payment_example(kind="standard", force_tag=None):
    cur = random.choices(["INR", "USD", "EUR", "GBP"], weights=[70, 18, 7, 5])[0]
    amt = rand_amount(cur)
    method = random.choice(list(METHOD_WORDS))
    if cur != "INR" and method == "UPI":
        method = "credit_card"
    status = random.choices(["success", "failed", "pending", "refunded"], weights=[60, 15, 12, 13])[0]
    payee = random.choice(MERCHANTS + [f"{random.choice(FIRST)} {random.choice(LAST)}"])
    iso, shown_date = rand_date()
    txn = rand_txn()
    a = fmt_amount(amt, cur)
    m = method_phrase(method)

    # Randomly drop optional fields so the model learns null (not invention).
    has_txn = random.random() < 0.7
    has_date = random.random() < 0.75
    has_payee = random.random() < 0.85
    tag = force_tag or "plain"

    verb = {"success": random.choice(["paid", "debited", "sent", "spent"]),
            "failed": "failed", "pending": "pending", "refunded": "refunded"}[status]
    txn_s = f" Ref {txn}." if has_txn else ""
    txn_s2 = f" (txn id {txn})" if has_txn else ""
    date_s = f" on {shown_date}" if has_date else ""
    to_s = f" to {payee}" if has_payee else ""
    at_s = f" at {payee}" if has_payee else ""

    if tag == "plain":
        if status == "success":
            text = random.choice([
                f"{a} {verb}{to_s} via {m}{date_s}.{txn_s}",
                f"Dear customer, your a/c has been debited by {a}{date_s} for payment{to_s} using {m}.{txn_s}",
                f"Hey, I just paid {a}{to_s} through {m}{date_s}{txn_s2}. Let me know once you get it!",
                f"Payment successful! {a} paid{at_s} via {m}{date_s}.{txn_s}",
                f"Thank you for your order. We have received your payment of {a} by {m}{date_s}.{txn_s}",
            ])
        elif status == "failed":
            text = random.choice([
                f"Your payment of {a}{to_s} using {m} has failed{date_s}.{txn_s} Any amount debited will be reversed.",
                f"Transaction declined: {a}{at_s} using {m}{date_s}.{txn_s}",
                f"ugh my {m} payment of {a}{to_s} failed again{date_s}{txn_s2}",
            ])
        elif status == "pending":
            text = random.choice([
                f"Your payment of {a}{to_s} via {m} is pending{date_s}.{txn_s} It may take up to 48 hours.",
                f"Transaction under process: {a}{to_s} using {m}{date_s}.{txn_s}",
            ])
        else:
            text = random.choice([
                f"Refund of {a}{date_s} has been processed to your {m}{(' from ' + payee) if has_payee else ''}.{txn_s}",
                f"Good news! {payee if has_payee else 'The merchant'} has refunded {a} to your {m}{date_s}.{txn_s}",
            ])
    elif tag == "balance_distractor":
        # Edge: a second amount (available balance) that must NOT be extracted.
        bal = fmt_amount(rand_amount(cur) * 3 + 1000, cur)
        status = "success"
        text = (f"A/c XX{random.randint(1000, 9999)} debited {a}{date_s} for {m} payment{to_s}.{txn_s} "
                f"Avl Bal: {bal}.")
    elif tag == "fee_distractor":
        fee = fmt_amount(round(random.uniform(5, 40), 2), cur)
        status = "success"
        text = (f"You paid {a}{to_s} by {m}{date_s} (a convenience fee of {fee} was charged separately)."
                f"{txn_s}")
    elif tag == "no_optional_fields":
        has_txn = has_date = has_payee = False
        status = "success"
        text = random.choice([f"Sent {a} with {m}. Done.", f"{a} paid using {m}"])
    elif tag == "chatty":
        status = "success"
        text = (f"hi team, quick one - I made a payment of {a}{to_s} last week with {m}{date_s}"
                f"{txn_s2} but my order still shows unpaid?? pls check asap. thanks, "
                f"{random.choice(FIRST)}")
    else:
        raise ValueError(tag)

    text = " ".join(text.split())
    # Label hygiene: a field is only labelled if its value really appears in the text.
    # (Without this, a template that omits the payee would still label it: a silent annotation bug.)
    target = {
        "amount": amt,
        "currency": cur,
        "payment_method": method,
        "transaction_id": txn if (has_txn and txn in text) else None,
        "payee": payee if (has_payee and payee in text) else None,
        "date": iso if (has_date and shown_date in text) else None,
        "status": status,
    }
    return {"task": "payment", "text": text, "target": target, "kind": kind, "tag": tag}


# ═════════════════════════════ ADDRESS (Adapter B) ═══════════════════════════
# Schema: name, street, city, state, postal_code, country  (null when absent)
ADDRESS_KEYS = ["name", "street", "city", "state", "postal_code", "country"]

IN_CITIES = [("Bengaluru", "Karnataka", "560"), ("Mumbai", "Maharashtra", "400"),
             ("Hyderabad", "Telangana", "500"), ("Chennai", "Tamil Nadu", "600"),
             ("Pune", "Maharashtra", "411"), ("New Delhi", "Delhi", "110"),
             ("Kolkata", "West Bengal", "700"), ("Kochi", "Kerala", "682"),
             ("Ahmedabad", "Gujarat", "380"), ("Jaipur", "Rajasthan", "302")]
IN_STREETS = ["MG Road", "Residency Road", "100 Feet Road", "Linking Road", "Banjara Hills Road No 12",
              "Anna Salai", "FC Road", "Park Street", "Marine Drive", "Outer Ring Road", "HSR Layout 27th Main",
              "Koramangala 5th Block", "Indiranagar 12th Main", "Jubilee Hills Road No 36"]
US_CITIES = [("Austin", "TX", "787"), ("Seattle", "WA", "981"), ("San Jose", "CA", "951"),
             ("Boston", "MA", "021"), ("Denver", "CO", "802"), ("Chicago", "IL", "606")]
US_STREETS = ["Main Street", "Oak Avenue", "Pine Street", "Maple Drive", "Lakeview Blvd", "Elm Street",
              "Sunset Avenue", "Cedar Lane"]
UK_CITIES = [("London", None, ["SW1A 1AA", "EC1A 1BB", "W1A 0AX", "N1 9GU"]),
             ("Manchester", None, ["M1 1AE", "M4 5JD"]), ("Bristol", None, ["BS1 4DJ", "BS8 1TH"])]
UK_STREETS = ["Baker Street", "King's Road", "Deansgate", "Park Lane", "Victoria Street", "Queen's Avenue"]


def address_example(kind="standard", force_tag=None):
    country = random.choices(["India", "USA", "UK"], weights=[65, 22, 13])[0]
    name = f"{random.choice(FIRST)} {random.choice(LAST)}"
    if country == "India":
        city, state, pin3 = random.choice(IN_CITIES)
        street = f"{random.choice(['#', 'No. ', 'Flat '])}{random.randint(1, 450)}, {random.choice(IN_STREETS)}"
        street = street.replace("# ", "#")
        postal = pin3 + f"{random.randint(1, 99):03d}"
        country_words = ["India", "IN", ""]
    elif country == "USA":
        city, state, z3 = random.choice(US_CITIES)
        street = f"{random.randint(10, 9999)} {random.choice(US_STREETS)}" + random.choice(["", f", Apt {random.randint(1, 40)}"])
        postal = z3 + f"{random.randint(0, 99):02d}"
        country_words = ["USA", "United States", "US"]
    else:
        city, state, codes = random.choice(UK_CITIES)
        street = f"{random.randint(1, 220)} {random.choice(UK_STREETS)}"
        postal = random.choice(codes)
        country_words = ["UK", "United Kingdom"]
    cw = random.choice(country_words)
    has_name = random.random() < 0.75
    has_postal = random.random() < 0.85
    has_state = state is not None and random.random() < 0.85
    tag = force_tag or "plain"

    st = f", {state}" if has_state else ""
    pc = f" {postal}" if has_postal else ""
    pc_dash = f" - {postal}" if has_postal else ""
    cs = f", {cw}" if cw else ""

    if tag == "plain":
        text = random.choice([
            f"Ship to: {name if has_name else ''}, {street}, {city}{st}{pc}{cs}",
            f"Please deliver my order to {street}, {city}{st}{pc_dash}{cs}." + (f" Recipient: {name}." if has_name else ""),
            f"{name if has_name else 'Customer'} here - new address is {street}, {city}{st}{pc}{cs}. Pls update.",
            f"Delivery address\n{name if has_name else ''}\n{street}\n{city}{st}{pc}\n{cw}",
            f"Hi, can you send the replacement to my office? {street}, {city}{st}{pc}{cs}"
            + (f" (attn: {name})" if has_name else ""),
        ])
    elif tag == "phone_distractor":
        # Edge: a phone number (6-10 digits) that must not become the postal code.
        phone = random.choice(["+91 98", "+1 512", "+44 7700"]) + " " + "".join(random.choices("0123456789", k=6))
        text = (f"Deliver to {name if has_name else 'me'} at {street}, {city}{st}{pc}{cs}. "
                f"Call {phone} before arriving.")
    elif tag == "landmark":
        lm = random.choice(["near the Metro station", "opp. City Mall", "behind HP petrol pump",
                            "next to Starbucks"])
        text = f"Address: {street} ({lm}), {city}{st}{pc}{cs}" + (f" - for {name}" if has_name else "")
    elif tag == "city_only":
        has_name = False
        has_postal = False
        has_state = False
        text = random.choice([f"I'm moving to {city}{cs} next month, can you deliver there?",
                              f"do you ship to {city}{cs}?"])
        target = {"name": None, "street": None, "city": city, "state": None, "postal_code": None,
                  "country": _norm_country(country) if cw else None}
        return {"task": "address", "text": " ".join(text.split()) if "\n" not in text else text,
                "target": target, "kind": kind, "tag": tag}
    else:
        raise ValueError(tag)

    clean = "\n".join(" ".join(line.split()) for line in text.split("\n")).strip()
    clean = clean.replace(": ,", ":").replace(" ,", ",").replace("\n\n", "\n").strip()
    target = {
        "name": name if (has_name and name in clean) else None,
        "street": street,
        "city": city,
        "state": state if has_state else None,
        "postal_code": postal if has_postal else None,
        "country": _norm_country(country) if cw else None,
    }
    return {"task": "address", "text": clean, "target": target, "kind": kind, "tag": tag}


def _norm_country(c):
    return {"India": "India", "USA": "USA", "UK": "UK"}[c]


# ═══════════════════════════════ builders ═══════════════════════════════════
def build(fn, n_train, n_val, n_test, edge_tags, prefix):
    rows = []
    # train/val: mostly plain, ~25% edge patterns (the model needs to SEE these to learn them)
    for _ in range(n_train + n_val):
        tag = random.choice(edge_tags) if random.random() < 0.25 else "plain"
        rows.append(fn(kind="standard" if tag == "plain" else "edge", force_tag=tag))
    random.shuffle(rows)
    train, val = rows[:n_train], rows[n_train:]
    # test: half plain, half edge, so evaluation stresses the hard cases explicitly
    test = [fn(kind="standard") for _ in range(n_test // 2)]
    test += [fn(kind="edge", force_tag=edge_tags[i % len(edge_tags)]) for i in range(n_test - n_test // 2)]
    for split, data in (("train", train), ("val", val), ("test", test)):
        for i, r in enumerate(data):
            r["id"] = f"{prefix}-{split}-{i:03d}"
    return train, val, test


def make_dpo_pairs(payment_rows, n=24):
    """Preference pairs: chosen = gold JSON; rejected = a plausible-but-worse output."""
    pairs = []
    corruptions = ["extra_prose", "hallucinated_id", "balance_as_amount", "missing_field", "wrong_types"]
    for i, r in enumerate(payment_rows[:n]):
        gold = r["target"]
        chosen = json.dumps(gold, ensure_ascii=False)
        c = corruptions[i % len(corruptions)]
        bad = dict(gold)
        if c == "extra_prose":
            rejected = "Sure! Here is the extracted payment information:\n" + chosen + \
                       "\nLet me know if you need anything else."
        elif c == "hallucinated_id":
            bad["transaction_id"] = gold["transaction_id"] or "TXN" + "".join(random.choices("0123456789", k=10))
            if gold["transaction_id"]:
                bad["transaction_id"] = "TXN0000000000"
            rejected = json.dumps(bad, ensure_ascii=False)
        elif c == "balance_as_amount":
            bad["amount"] = round(gold["amount"] * 7 + 1234.5, 2)
            rejected = json.dumps(bad, ensure_ascii=False)
        elif c == "missing_field":
            bad.pop("status"); bad.pop("date")
            rejected = json.dumps(bad, ensure_ascii=False)
        else:
            bad["amount"] = str(gold["amount"])
            bad["payment_method"] = bad["payment_method"].replace("_", " ").title()
            rejected = json.dumps(bad, ensure_ascii=False)
        pairs.append({"id": f"dpo-{i:03d}", "prompt": r["text"], "chosen": chosen, "rejected": rejected,
                      "why_rejected": c})
    return pairs


def make_drift_batch(n=40):
    """A later week of traffic: more USD/EUR, a new method (crypto/BNPL), Hinglish, longer messages."""
    rows = []
    for i in range(n):
        r = payment_example(kind="drift")
        roll = random.random()
        if roll < 0.3:
            r["text"] = r["text"] + " Next instalment via BNPL (Simpl, pay in 3)."
            r["tag"] = "new_method_bnpl"
        elif roll < 0.5:
            t = r["target"]
            r["text"] = (f"bhai maine {t['payee'] or 'unko'} ko {t['amount']:,} {t['currency']} bhej diya "
                         f"{t['payment_method'].replace('_', ' ')} se, abhi tak confirm nahi hua, check karo pls")
            r["target"] = {**t, "transaction_id": None, "payee": t["payee"], "date": None, "status": "pending"}
            r["tag"] = "hinglish"
        elif roll < 0.7:
            r["text"] = ("FWD: FWD: Re: order issue -- " + r["text"] + " " +
                         "Please see the thread below for details. " * random.randint(3, 6)).strip()
            r["tag"] = "long_thread"
        else:
            r["tag"] = "normal"
        r["id"] = f"drift-{i:03d}"
        rows.append(r)
    return rows


# ═════════════════════ CHALLENGE (held-out phrasings, never in training) ═════════════════════
# The regular test set uses the same templates as training, so a fine-tuned model can score ~100% on it.
# These rows use phrasings, number formats and places the model has NEVER seen. They measure generalisation,
# and they are where partial answers and silent failures show up.
NEW_PAYEES = ["Hulu", "Zepto", "Blinkit", "Urban Company", "PVR Cinemas", "Lenskart", "Cult.fit", "Dunzo"]
NEW_PEOPLE = ["Ramesh", "Lakshmi", "Farhan", "Tom", "Ayesha", "Venkat"]


def payment_challenge(rng, n_per=2):
    rows = []
    for _ in range(n_per):
        p = rng.choice(NEW_PAYEES)
        who = rng.choice(NEW_PEOPLE)
        d = rng.randint(2, 27)
        m = rng.randint(1, 12)
        y = rng.choice([2025, 2026])
        iso = f"{y}-{m:02d}-{d:02d}"
        ref = "".join(rng.choices("0123456789", k=12))
        lakh = rng.choice([120000, 250000, 175500])
        lakh_s = {120000: "1,20,000", 250000: "2,50,000", 175500: "1,75,500"}[lakh]
        whole = rng.choice([2500, 799, 4999])
        usd = round(rng.uniform(5, 60), 2)
        ordinal = {1: "st", 2: "nd", 3: "rd", 21: "st", 22: "nd", 23: "rd"}.get(d, "th")
        cases = [
            ("lakh_format", f"Rs {lakh_s} transferred to {p} by NEFT on {d} {MONTHS[m-1]} {y}. UTR {ref}.",
             {"amount": lakh, "currency": "INR", "payment_method": "bank_transfer", "transaction_id": ref,
              "payee": p, "date": iso, "status": "success"}),
            ("slash_dash_suffix", f"Rs. {whole:,}/- paid to {p} via UPI. UPI Ref No {ref}.",
             {"amount": whole, "currency": "INR", "payment_method": "UPI", "transaction_id": ref,
              "payee": p, "date": None, "status": "success"}),
            ("relative_date", f"yesterday I paid {p} ${usd} on my credit card, it still says processing",
             {"amount": usd, "currency": "USD", "payment_method": "credit_card", "transaction_id": None,
              "payee": p, "date": None, "status": "pending"}),
            ("word_currency", f"sent {whole} rupees to {who} on GPay just now",
             {"amount": whole, "currency": "INR", "payment_method": "UPI", "transaction_id": None,
              "payee": who, "date": None, "status": "success"}),
            ("partial_refund", f"{p}: a partial refund of INR {whole} (out of your INR {whole * 3} order) has been "
                               f"credited to your debit card on {d}{ordinal} {MONTHS[m-1]} {y}.",
             {"amount": whole, "currency": "INR", "payment_method": "debit_card", "transaction_id": None,
              "payee": p, "date": iso, "status": "refunded"}),
            ("reordered_fields", f"UPI/{ref}/{p}/INR {whole}.00/{iso}/SUCCESS",
             {"amount": whole, "currency": "INR", "payment_method": "UPI", "transaction_id": ref,
              "payee": p, "date": iso, "status": "success"}),
            ("on_hold", f"Your {p} order payment of £{usd} by PayPal wallet is on hold for review.",
             {"amount": usd, "currency": "GBP", "payment_method": "wallet", "transaction_id": None,
              "payee": p, "date": None, "status": "pending"}),
        ]
        for tag, text, target in cases:
            rows.append({"task": "payment", "text": text, "target": target, "kind": "challenge", "tag": tag})
    return rows


def address_challenge(rng, n_per=2):
    rows = []
    for _ in range(n_per):
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        other = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        hn = rng.randint(2, 98)
        cases = [
            ("old_vs_new", f"Please don't use my old address (22 MG Road, Pune). Ship to {hn} Lake View Road, "
                           f"Kochi, Kerala 682011, India instead.",
             {"name": None, "street": f"{hn} Lake View Road", "city": "Kochi", "state": "Kerala",
              "postal_code": "682011", "country": "India"}),
            ("unseen_city", f"Deliver to {name}, House {hn}, Sector 21, Gurugram, Haryana 122016",
             {"name": name, "street": f"House {hn}, Sector 21", "city": "Gurugram", "state": "Haryana",
              "postal_code": "122016", "country": None}),
            ("care_of", f"Ship to {name} c/o {other}, {hn} Park Street, Kolkata, West Bengal 700016, India",
             {"name": name, "street": f"{hn} Park Street", "city": "Kolkata", "state": "West Bengal",
              "postal_code": "700016", "country": "India"}),
            ("uk_flat_first", f"{name}, Flat {hn % 9 + 1}, {hn} Baker Street, London NW1 6XE, UK",
             {"name": name, "street": f"Flat {hn % 9 + 1}, {hn} Baker Street", "city": "London", "state": None,
              "postal_code": "NW1 6XE", "country": "UK"}),
            ("us_full_state", f"new address: {hn * 37} Burnside St, Portland, Oregon 97205, United States",
             {"name": None, "street": f"{hn * 37} Burnside St", "city": "Portland", "state": "Oregon",
              "postal_code": "97205", "country": "USA"}),
            ("all_lowercase", f"pls deliver to {hn} residency road bengaluru karnataka 560025",
             {"name": None, "street": f"{hn} residency road", "city": "bengaluru", "state": "karnataka",
              "postal_code": "560025", "country": None}),
            ("order_number_distractor", f"Order #{rng.randint(400000, 499999)} for {name}: deliver to {hn} Anna "
                                        f"Salai, Chennai, Tamil Nadu 600002.",
             {"name": name, "street": f"{hn} Anna Salai", "city": "Chennai", "state": "Tamil Nadu",
              "postal_code": "600002", "country": None}),
        ]
        for tag, text, target in cases:
            rows.append({"task": "address", "text": text, "target": target, "kind": "challenge", "tag": tag})
    return rows


def write_jsonl(name, rows):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def main():
    random.seed(DATA_SEED)
    os.makedirs(OUT, exist_ok=True)
    p_train, p_val, p_test = build(payment_example, 320, 40, 40,
                                   ["balance_distractor", "fee_distractor", "no_optional_fields", "chatty"], "pay")
    a_train, a_val, a_test = build(address_example, 320, 40, 40,
                                   ["phone_distractor", "landmark", "city_only"], "addr")
    # Held-out challenge rows go at the END of each test set (separate RNG: the rows above stay unchanged).
    crng = random.Random(DATA_SEED + 1)
    for test, extra, prefix in ((p_test, payment_challenge(crng), "pay"), (a_test, address_challenge(crng), "addr")):
        for i, r in enumerate(extra, start=len(test)):
            r["id"] = f"{prefix}-test-{i:03d}"
        test.extend(extra)
    files = {
        "payment_train.jsonl": p_train, "payment_val.jsonl": p_val, "payment_test.jsonl": p_test,
        "address_train.jsonl": a_train, "address_val.jsonl": a_val, "address_test.jsonl": a_test,
        "dpo_pairs.jsonl": make_dpo_pairs(p_val),
        "drift_batch.jsonl": make_drift_batch(),
    }
    for name, rows in files.items():
        write_jsonl(name, rows)
        print(f"wrote data/{name:<22} {len(rows):>4} rows")


if __name__ == "__main__":
    main()
