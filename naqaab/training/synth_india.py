"""Synthetic Indian PII documents with exact character spans.

Public PII datasets are US/EU-centric. This generator adds Indian names (across regions
and communities), addresses with PIN codes, organisations, and checksum-valid IDs, in
document types common in India (KYC, bank, hospital, HR, rental, e-commerce, chat).

Train and test use *disjoint* templates so evaluation measures generalisation, not
template memorisation.
"""

from __future__ import annotations

import json
import random
import re
import string
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from naqaab.validators.checksums import gstin_check_char, luhn_check_digit, verhoeff_check_digit

# --- Vocabulary ------------------------------------------------------------------------

FIRST = [
    "Aarav",
    "Vivaan",
    "Aditya",
    "Arjun",
    "Rohan",
    "Rahul",
    "Amit",
    "Sanjay",
    "Vikram",
    "Karan",
    "Nikhil",
    "Siddharth",
    "Manish",
    "Rajesh",
    "Suresh",
    "Ramesh",
    "Anil",
    "Deepak",
    "Pranav",
    "Yash",
    "Harsh",
    "Kunal",
    "Abhishek",
    "Gaurav",
    "Varun",
    "Akash",
    "Priya",
    "Ananya",
    "Diya",
    "Isha",
    "Kavya",
    "Neha",
    "Pooja",
    "Sneha",
    "Shreya",
    "Riya",
    "Aishwarya",
    "Divya",
    "Meera",
    "Anjali",
    "Sunita",
    "Lakshmi",
    "Kavita",
    "Nandini",
    "Pallavi",
    "Swati",
    "Tanvi",
    "Shruti",
    "Bhavna",
    "Rekha",
    "Geeta",
    "Venkatesh",
    "Srinivas",
    "Karthik",
    "Arun",
    "Balaji",
    "Murugan",
    "Senthil",
    "Ganesh",
    "Prakash",
    "Raghav",
    "Sai",
    "Lakshmanan",
    "Padma",
    "Revathi",
    "Deepa",
    "Vani",
    "Sowmya",
    "Keerthana",
    "Subramaniam",
    "Harini",
    "Madhavi",
    "Sourav",
    "Arindam",
    "Debashis",
    "Sayan",
    "Ritwik",
    "Moumita",
    "Sudipta",
    "Tanushree",
    "Ananya",
    "Ipsita",
    "Mohammed",
    "Imran",
    "Faisal",
    "Arif",
    "Salman",
    "Zaid",
    "Ayaan",
    "Fatima",
    "Ayesha",
    "Zoya",
    "Sana",
    "Nazia",
    "Farhan",
    "Gurpreet",
    "Harpreet",
    "Manpreet",
    "Jaspreet",
    "Simran",
    "Navjot",
    "Amandeep",
    "Baljit",
    "Joseph",
    "Thomas",
    "George",
    "Mathew",
    "Anthony",
    "Mary",
    "Elizabeth",
    "Rosamma",
    "Jincy",
    "Neethu",
    "Abraham",
    "Tenzin",
    "Lalremruata",
    "Rinchen",
    "Bikash",
    "Pema",
]

LAST = [
    "Sharma",
    "Verma",
    "Gupta",
    "Agarwal",
    "Mishra",
    "Tiwari",
    "Pandey",
    "Srivastava",
    "Yadav",
    "Singh",
    "Chauhan",
    "Rathore",
    "Patel",
    "Shah",
    "Mehta",
    "Desai",
    "Joshi",
    "Kulkarni",
    "Deshpande",
    "Patil",
    "Jadhav",
    "Pawar",
    "Gokhale",
    "Iyer",
    "Iyengar",
    "Krishnan",
    "Subramanian",
    "Raghunathan",
    "Nair",
    "Menon",
    "Pillai",
    "Reddy",
    "Rao",
    "Naidu",
    "Chowdary",
    "Gowda",
    "Hegde",
    "Shetty",
    "Kamath",
    "Banerjee",
    "Chatterjee",
    "Mukherjee",
    "Ghosh",
    "Bose",
    "Das",
    "Sen",
    "Dutta",
    "Roy",
    "Sarkar",
    "Mondal",
    "Khan",
    "Sheikh",
    "Ansari",
    "Qureshi",
    "Siddiqui",
    "Syed",
    "Hussain",
    "Gill",
    "Sandhu",
    "Dhillon",
    "Grewal",
    "Bajwa",
    "Kaur",
    "Fernandes",
    "D'Souza",
    "Pereira",
    "Rodrigues",
    "Thomas",
    "Kurian",
    "Varghese",
    "Bhatt",
    "Thakur",
    "Negi",
    "Rawat",
    "Bisht",
    "Sahu",
    "Mohanty",
    "Panda",
    "Behera",
    "Borah",
    "Baruah",
    "Saikia",
    "Lepcha",
]

TITLES = ("Mr.", "Mrs.", "Ms.", "Dr.", "Shri", "Smt.", "Kumari", "Prof.")

CITIES_STATES = (
    ("Mumbai", "Maharashtra", "400"), ("Pune", "Maharashtra", "411"),
    ("Nagpur", "Maharashtra", "440"), ("Delhi", "Delhi", "110"), ("Noida", "Uttar Pradesh", "201"),
    ("Lucknow", "Uttar Pradesh", "226"), ("Kanpur", "Uttar Pradesh", "208"),
    ("Bengaluru", "Karnataka", "560"), ("Mysuru", "Karnataka", "570"),
    ("Chennai", "Tamil Nadu", "600"), ("Coimbatore", "Tamil Nadu", "641"),
    ("Madurai", "Tamil Nadu", "625"), ("Hyderabad", "Telangana", "500"),
    ("Visakhapatnam", "Andhra Pradesh", "530"), ("Vijayawada", "Andhra Pradesh", "520"),
    ("Kolkata", "West Bengal", "700"), ("Bhubaneswar", "Odisha", "751"),
    ("Guwahati", "Assam", "781"), ("Patna", "Bihar", "800"), ("Ranchi", "Jharkhand", "834"),
    ("Ahmedabad", "Gujarat", "380"), ("Surat", "Gujarat", "395"), ("Jaipur", "Rajasthan", "302"),
    ("Udaipur", "Rajasthan", "313"), ("Bhopal", "Madhya Pradesh", "462"),
    ("Indore", "Madhya Pradesh", "452"), ("Chandigarh", "Chandigarh", "160"),
    ("Ludhiana", "Punjab", "141"), ("Amritsar", "Punjab", "143"),
    ("Dehradun", "Uttarakhand", "248"),
    ("Kochi", "Kerala", "682"), ("Thiruvananthapuram", "Kerala", "695"), ("Panaji", "Goa", "403"),
    ("Shillong", "Meghalaya", "793"), ("Raipur", "Chhattisgarh", "492"),
    ("Srinagar", "Jammu and Kashmir", "190"), ("Gangtok", "Sikkim", "737"),
)  # fmt: skip

LOCALITIES = (
    "Andheri East",
    "Koramangala",
    "Indiranagar",
    "Salt Lake",
    "Banjara Hills",
    "Anna Nagar",
    "Vasant Kunj",
    "Kothrud",
    "Gomti Nagar",
    "Navrangpura",
    "Civil Lines",
    "Jubilee Hills",
    "Whitefield",
    "Powai",
    "Malviya Nagar",
    "Sector 62",
    "Rajajinagar",
    "T. Nagar",
    "Ballygunge",
    "Kakkanad",
    "Model Town",
    "Shivaji Nagar",
    "Hazratganj",
    "Saket",
)
STREET_KINDS = ("Road", "Marg", "Street", "Cross", "Main Road", "Lane", "Nagar", "Colony")
BUILDINGS = ("Apartments", "Residency", "Towers", "Enclave", "Heights", "Society", "Niwas")

ORGS = (
    "State Bank of India", "HDFC Bank", "ICICI Bank", "Axis Bank", "Kotak Mahindra Bank",
    "Punjab National Bank", "Bank of Baroda", "Canara Bank", "Infosys", "Tata Consultancy Services",
    "Wipro", "HCLTech", "Tech Mahindra", "Reliance Industries", "Larsen & Toubro",
    "Apollo Hospitals", "Fortis Healthcare", "Manipal Hospitals", "AIIMS Delhi",
    "Narayana Health", "Flipkart", "Zomato", "Swiggy", "Paytm", "PhonePe", "Ola", "Zerodha",
    "Bajaj Finserv", "LIC of India", "Star Health Insurance", "Mahindra & Mahindra",
    "Asian Paints", "Hindustan Unilever", "ITC Limited", "Bharti Airtel", "Jio Platforms",
)  # fmt: skip
ORG_WORDS = (
    "Shree",
    "Sai",
    "Ganesh",
    "Lakshmi",
    "Bharat",
    "Sunrise",
    "Navkar",
    "Om",
    "Krishna",
    "Sapphire",
    "Vardhman",
    "Pragati",
    "Kaveri",
    "Ganga",
    "Himalaya",
    "Trident",
)
ORG_SUFFIX = (
    "Pvt Ltd",
    "Private Limited",
    "Enterprises",
    "Traders",
    "Technologies",
    "Industries",
    "Solutions LLP",
    "Associates",
    "Hospital",
    "Clinic",
    "& Sons",
)

RELIGIONS = ("Hindu", "Muslim", "Christian", "Sikh", "Buddhist", "Jain", "Parsi")
CASTES = ("General", "OBC", "SC", "ST", "EWS")
BLOOD = ("A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-")
GENDERS = ("Male", "Female", "Transgender")
UPI_PSP = ("okaxis", "oksbi", "okhdfcbank", "okicici", "ybl", "paytm", "upi", "ibl", "axl")
EMAIL_DOMAINS = ("gmail.com", "yahoo.co.in", "outlook.com", "rediffmail.com", "hotmail.com")

# --- Value generators -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Person:
    first: str
    last: str

    @property
    def full(self) -> str:
        return f"{self.first} {self.last}"


def _digits(r: random.Random, n: int) -> str:
    return "".join(r.choice(string.digits) for _ in range(n))


def _upper(r: random.Random, n: int) -> str:
    return "".join(r.choice(string.ascii_uppercase) for _ in range(n))


def aadhaar(r: random.Random) -> str:
    payload = r.choice("23456789") + _digits(r, 10)
    d = payload + verhoeff_check_digit(payload)
    return r.choice((f"{d[:4]} {d[4:8]} {d[8:]}", d, f"{d[:4]}-{d[4:8]}-{d[8:]}"))


def pan(r: random.Random, p: Person | None = None) -> str:
    fifth = p.last[0].upper() if p else r.choice(string.ascii_uppercase)
    return _upper(r, 3) + "P" + fifth + _digits(r, 4) + _upper(r, 1)


def gstin(r: random.Random) -> str:
    payload = f"{r.randint(1, 37):02d}" + _upper(r, 3) + "C" + _upper(r, 1) + _digits(r, 4)
    payload += _upper(r, 1) + r.choice("123456789") + "Z"
    return payload + gstin_check_char(payload)


def card(r: random.Random) -> str:
    payload = r.choice(("4", "5", "6")) + _digits(r, 14)
    d = payload + luhn_check_digit(payload)
    return r.choice((" ".join(d[i : i + 4] for i in range(0, 16, 4)), d))


def phone(r: random.Random) -> str:
    n = r.choice("6789") + _digits(r, 9)
    return r.choice(
        (
            f"+91 {n[:5]} {n[5:]}",
            f"+91-{n}",
            n,
            f"0{n}",
            f"{n[:5]} {n[5:]}",
            f"+91 {n[:3]} {n[3:6]} {n[6:]}",
        )
    )


def landline(r: random.Random) -> str:
    return f"0{r.choice(('22', '11', '80', '44', '40', '33', '20'))}-{_digits(r, 8)}"


def dob(r: random.Random) -> str:
    d = date(1950, 1, 1) + timedelta(days=r.randint(0, 365 * 55))
    return r.choice(
        (
            d.strftime("%d/%m/%Y"),
            d.strftime("%d-%m-%Y"),
            d.strftime("%d %B %Y"),
            d.strftime("%Y-%m-%d"),
            d.strftime("%d %b %Y"),
            d.strftime("%d.%m.%Y"),
        )
    )


def recent_date(r: random.Random) -> str:
    d = date(2019, 1, 1) + timedelta(days=r.randint(0, 365 * 7))
    return r.choice(
        (
            d.strftime("%d/%m/%Y"),
            d.strftime("%d %B %Y"),
            d.strftime("%Y-%m-%d"),
            d.strftime("%d-%b-%Y"),
        )
    )


def city_state(r: random.Random) -> tuple[str, str, str]:
    c, s, pin3 = r.choice(CITIES_STATES)
    return c, s, pin3 + _digits(r, 3)


def street(r: random.Random) -> str:
    kind = r.random()
    if kind < 0.35:
        return f"{r.randint(1, 999)}, {r.choice(LOCALITIES)}"
    if kind < 0.7:
        return (
            f"Flat {r.randint(101, 1204)}, {r.choice(ORG_WORDS)} {r.choice(BUILDINGS)}, "
            f"{r.choice(LOCALITIES)}"
        )
    return f"{r.randint(1, 99)}/{r.randint(1, 300)}, {r.choice(LAST)} {r.choice(STREET_KINDS)}"


def org(r: random.Random) -> str:
    if r.random() < 0.5:
        return r.choice(ORGS)
    return f"{r.choice(ORG_WORDS)} {r.choice(ORG_WORDS + tuple(LAST))} {r.choice(ORG_SUFFIX)}"


def email(r: random.Random, p: Person) -> str:
    user = r.choice(
        (
            f"{p.first}.{p.last}",
            f"{p.first}{r.randint(1, 999)}",
            f"{p.first[0]}{p.last}",
            f"{p.last}.{p.first}{r.randint(70, 99)}",
        )
    )
    return f"{user.lower().replace(chr(39), '')}@{r.choice(EMAIL_DOMAINS)}"


def username(r: random.Random, p: Person) -> str:
    return r.choice(
        (
            f"{p.first.lower()}_{r.randint(1, 9999)}",
            f"{p.first[0].lower()}{p.last.lower().replace(chr(39), '')}",
            f"the{p.first.lower()}{r.randint(1, 99)}",
        )
    )


def upi(r: random.Random, p: Person) -> str:
    base = r.choice((p.first.lower(), f"{p.first.lower()}.{p.last.lower()}", phone(r)[-10:]))
    return f"{base.replace(chr(39), '')}@{r.choice(UPI_PSP)}"


def ifsc(r: random.Random) -> str:
    return (
        r.choice(("SBIN", "HDFC", "ICIC", "UTIB", "KKBK", "PUNB", "BARB", "CNRB"))
        + "0"
        + _digits(r, 6)
    )


SIMPLE_IDS: dict[str, Callable[[random.Random], str]] = {
    "account": lambda r: _digits(r, r.choice((11, 12, 14, 15, 16))),
    "voter": lambda r: _upper(r, 3) + _digits(r, 7),
    "passport": lambda r: r.choice("JKLMNPRSTUVZ") + str(r.randint(1, 9)) + _digits(r, 6),
    "dl": lambda r: (
        f"{r.choice(('MH', 'KA', 'DL', 'TN', 'UP', 'GJ'))}{r.randint(1, 50):02d} "
        f"{r.randint(1995, 2024)}{_digits(r, 7)}"
    ),
    "vehicle": lambda r: (
        f"{r.choice(('MH', 'KA', 'DL', 'TN', 'UP', 'WB'))} {r.randint(1, 50):02d} "
        f"{_upper(r, 2)} {_digits(r, 4)}"
    ),
    "uan": lambda r: "10" + _digits(r, 10),
    "abha": lambda r: f"{_digits(r, 2)}-{_digits(r, 4)}-{_digits(r, 4)}-{_digits(r, 4)}",
    "mrn": lambda r: r.choice(("MRN", "UHID", "IP", "OPD")) + _digits(r, r.choice((6, 8, 9))),
    "empid": lambda r: r.choice(("EMP", "E", "TCS", "INF", "")) + _digits(r, r.choice((5, 6, 7))),
    "policy": lambda r: f"{_digits(r, 4)}/{_digits(r, 6)}/{r.randint(20, 26)}/{_digits(r, 3)}",
    "order": lambda r: "OD" + _digits(r, 18),
    "ip": lambda r: (
        f"{r.randint(11, 223)}.{r.randint(0, 255)}.{r.randint(0, 255)}.{r.randint(1, 254)}"
    ),
    "password": lambda r: (
        r.choice(("Welcome@", "India#", "Pass@", "Mumbai$", "Qwerty!"))
        + _digits(r, r.randint(2, 4))
    ),
}

# slot -> model label. Slots not listed here (e.g. order numbers) are filled but unlabelled.
SLOT_LABEL: dict[str, str | None] = {
    "name": "PERSON", "first": "PERSON", "name2": "PERSON", "first2": "PERSON",
    "org": "ORGANIZATION", "street": "ADDRESS", "pin": "ADDRESS", "fulladdr": "ADDRESS",
    "city": "LOCATION", "state": "LOCATION",
    "dob": "DATE_OF_BIRTH", "date": "DATE", "date2": "DATE",
    "email": "EMAIL", "phone": "PHONE", "phone2": "PHONE", "landline": "PHONE",
    "aadhaar": "ID_NUMBER", "pan": "ID_NUMBER", "gstin": "ID_NUMBER", "card": "ID_NUMBER",
    "account": "ID_NUMBER", "ifsc": "ID_NUMBER", "upi": "ID_NUMBER", "voter": "ID_NUMBER",
    "passport": "ID_NUMBER", "dl": "ID_NUMBER", "vehicle": "ID_NUMBER", "uan": "ID_NUMBER",
    "abha": "ID_NUMBER", "mrn": "ID_NUMBER", "empid": "ID_NUMBER", "policy": "ID_NUMBER",
    "order": None, "amount": None, "ip": "NETWORK_ID", "username": "USERNAME",
    "password": "SECRET", "religion": "SENSITIVE_ATTRIBUTE", "caste": "SENSITIVE_ATTRIBUTE",
    "blood": "SENSITIVE_ATTRIBUTE", "gender": "SENSITIVE_ATTRIBUTE",
}  # fmt: skip


def _slot_values(r: random.Random) -> dict[str, str]:
    """One coherent identity per document (email matches name, PIN matches city...)."""
    p = Person(r.choice(FIRST), r.choice(LAST))
    p2 = Person(r.choice(FIRST), r.choice(LAST))
    c, s, pin_code = city_state(r)
    st = street(r)
    name = p.full if r.random() < 0.85 else f"{p.first} {r.choice(LAST)} {p.last}"
    if r.random() < 0.1:
        name = name.upper()
    v = {
        "name": name, "first": p.first, "name2": p2.full, "first2": p2.first,
        "org": org(r), "street": st, "pin": pin_code, "city": c, "state": s,
        "fulladdr": f"{st}, {c}, {s} - {pin_code}",
        "dob": dob(r), "date": recent_date(r), "date2": recent_date(r),
        "email": email(r, p), "phone": phone(r), "phone2": phone(r), "landline": landline(r),
        "aadhaar": aadhaar(r), "pan": pan(r, p), "gstin": gstin(r), "card": card(r),
        "ifsc": ifsc(r), "upi": upi(r, p), "username": username(r, p),
        "religion": r.choice(RELIGIONS), "caste": r.choice(CASTES), "blood": r.choice(BLOOD),
        "gender": r.choice(GENDERS), "amount": f"{r.randint(500, 950000):,}",
        "title": r.choice(TITLES), "age": str(r.randint(18, 85)),
    }  # fmt: skip
    for k, fn in SIMPLE_IDS.items():
        v[k] = fn(r)
    return v


# --- Templates ---------------------------------------------------------------------------
# {slot} is filled and labelled per SLOT_LABEL; {title}/{age}/{amount} are filled unlabelled.

TRAIN_TEMPLATES: tuple[str, ...] = (
    "KYC FORM\nName: {name}\nDate of Birth: {dob}\nGender: {gender}\nAadhaar No: {aadhaar}\n"
    "PAN: {pan}\nAddress: {fulladdr}\nMobile: {phone}\nEmail: {email}",
    "I, {name}, residing at {street}, {city}, hereby declare that the information provided "
    "is true. My Aadhaar number is {aadhaar} and PAN is {pan}.",
    "Dear {title} {name},\nYour account {account} with {org} has been credited with Rs. "
    "{amount} on {date}. For queries call {landline}.",
    "Beneficiary: {name}\nA/C No: {account}\nIFSC: {ifsc}\nBank: {org}\nBranch: {city}",
    "DISCHARGE SUMMARY\nPatient: {name}  Age/Sex: {age}/{gender}\nUHID: {mrn}\nAdmitted: "
    "{date}  Discharged: {date2}\nBlood Group: {blood}\nAttending: Dr. {name2}\nHospital: {org}",
    "Offer Letter\n{date}\n\nDear {name},\nWe are pleased to offer you the position at {org}. "
    "Your employee ID will be {empid} and UAN {uan}. Please report to our {city} office.",
    "RENT AGREEMENT\nThis agreement is made on {date} between {name} (Owner), residing at "
    "{fulladdr}, and {name2} (Tenant), PAN {pan}.",
    "Hi {first}, your order {order} will be delivered to {street}, {city} {pin} today. "
    "Our delivery partner {first2} ({phone}) will call you.",
    "{first}: bhai account number bhej de\n{first2}: {account} ifsc {ifsc}\n{first}: ok "
    "aur upi?\n{first2}: {upi}",
    "Please find attached my resume.\n\nRegards,\n{name}\n{phone} | {email}\n{city}, {state}",
    "FIR No. 112/2024\nComplainant: {name}, S/o {name2}, Age {age}, R/o {fulladdr}\n"
    "Mobile: {phone}\nDate of incident: {date}",
    "GST INVOICE\nSeller: {org}\nGSTIN: {gstin}\nBuyer: {name}\nShip to: {fulladdr}\n"
    "Contact: {phone}",
    "Payment of Rs {amount} received from card {card} by {name} on {date}.",
    "Voter ID: {voter}\nElector's Name: {name}\nFather's Name: {name2}\nGender: {gender}\n"
    "DOB: {dob}",
    "Passport No. {passport} issued to {name} at {city}. Date of birth {dob}.",
    "Driving Licence: {dl}\nName: {name}\nAddress: {fulladdr}\nBlood Group: {blood}",
    "Vehicle {vehicle} registered to {name} was fined on {date} near {city}.",
    "Student {name} (DOB {dob}), Category: {caste}, Religion: {religion}, Contact {phone}.",
    "Login attempt for user {username} from IP {ip} at {date}. Password reset to {password}.",
    "Policy No: {policy}\nInsured: {name}\nNominee: {name2}\nABHA ID: {abha}\nInsurer: {org}",
    "Mr {name} from {city} called on {phone} asking about his loan with {org}.",
    "Meeting notes: {first} and {first2} discussed the {org} contract. Follow up by {date}.",
    "Sent Rs {amount} to {upi} ({name}) via UPI on {date}.",
    "Contact person: {title} {name}, {org}, {street}, {city} - {pin}. Ph: {landline}",
    "Hello, mera naam {name} hai, main {city} se hoon. Mera number {phone} hai.",
    "Employee {name} (ID {empid}) has resigned. Last working day {date}. Forward dues to "
    "account {account}, {org}.",
    "Lab report for {name}, {age} yrs, {gender}. Sample collected {date} at {org}, {city}.",
    "Customer {name} complained that card ending {card} was charged twice. Email: {email}",
    "Shipping label\nTo: {name}\n{fulladdr}\nPhone: {phone}",
    "The candidate {name}, born {dob}, holds PAN {pan} and Aadhaar {aadhaar}.",
    "Tenant verification: {name}, permanent address {fulladdr}, ID proof Voter ID {voter}.",
    "From: {email}\nTo: hr@{org_domain}\nSubject: Leave application\n\nI, {name}, request "
    "leave from {date} to {date2}.",
    "Dear {first}, your OTP will never be asked by {org}. Do not share your card {card}.",
    "Nominee details: {name2}, relationship: spouse, DOB {dob}, Aadhaar {aadhaar}.",
    "{name} | {email} | {phone} | {city}",
)

TEST_TEMPLATES: tuple[str, ...] = (
    "Account opening request from {name}, DOB {dob}, residing at {fulladdr}. PAN {pan}, "
    "mobile {phone}.",
    "Patient {name} ({gender}, {age}) visited {org} on {date}. MRN {mrn}. Blood: {blood}.",
    "Hey {first}, transfer the money to {upi} or account {account} (IFSC {ifsc}).",
    "Name of applicant: {name}\nAadhaar: {aadhaar}\nAddress: {street}, {city}, {state} {pin}",
    "Shri {name}, S/o {name2}, holding driving licence {dl}, was present on {date}.",
    "Reach me at {email} or {phone}. I live in {city}.",
    "{org} payroll: {name}, emp {empid}, UAN {uan}, bank a/c {account}.",
    "Received complaint from {name} regarding vehicle {vehicle} parked at {street}.",
    "Religion: {religion}; Category: {caste}; Name: {name}; DOB: {dob}",
    "Server log: user {username} logged in from {ip} on {date}.",
    "Invoice issued by {org} (GSTIN {gstin}) to {name}, {city}.",
    "Passport {passport} belonging to {name} was found at {city} airport on {date}.",
)


def _render(template: str, v: dict[str, str]) -> tuple[str, list[tuple[int, int, str]]]:
    out: list[str] = []
    spans: list[tuple[int, int, str]] = []
    pos = 0
    cursor = 0
    for m in re.finditer(r"\{(\w+)\}", template):
        lit = template[cursor : m.start()]
        out.append(lit)
        pos += len(lit)
        slot = m.group(1)
        value = v["org"].lower().replace(" ", "") + ".in" if slot == "org_domain" else v[slot]
        label = SLOT_LABEL.get(slot)
        if label is not None:
            spans.append((pos, pos + len(value), label))
        out.append(value)
        pos += len(value)
        cursor = m.end()
    out.append(template[cursor:])
    return "".join(out), spans


def generate(n: int, split: str = "train", seed: int = 0) -> Iterator[dict[str, object]]:
    templates = TRAIN_TEMPLATES if split == "train" else TEST_TEMPLATES
    r = random.Random(f"{seed}-{split}")
    for i in range(n):
        text, spans = _render(r.choice(templates), _slot_values(r))
        yield {"id": f"in-{split}-{i}", "text": text, "spans": spans, "source": "synth_india"}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--split", choices=("train", "test"), default="train")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    with a.out.open("w") as f:
        for doc in generate(a.n, a.split):
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
