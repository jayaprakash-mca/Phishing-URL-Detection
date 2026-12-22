
import pandas as pd
import re
import ipaddress
from urllib.parse import urlsplit


def extract_features(url):
    url = url.strip()

    try:
        parsed = urlsplit(url)
        domain = parsed.hostname or ""

        if parsed.scheme not in ("http", "https") or not domain:
            return None

        if any(c.isspace() for c in url):
            return None

        # Validate port if present
        port = parsed.port

    except ValueError:
        return None

    try:
        ipaddress.ip_address(domain)
        is_ip = 1
    except ValueError:
        is_ip = 0

    length = len(url)
    digits = sum(c.isdigit() for c in url)
    letters = sum(c.isalpha() for c in url)
    special = sum(not c.isalnum() for c in url)

    return {
        "URLLength": length,
        "DomainLength": len(domain),
        "IsDomainIP": is_ip,
        "IsHTTPS": int(parsed.scheme == "https"),
        "NoOfDots": url.count("."),
        "NoOfHyphens": url.count("-"),
        "NoOfAtSymbols": url.count("@"),
        "NoOfQuestionMarks": url.count("?"),
        "NoOfEquals": url.count("="),
        "NoOfAmpersands": url.count("&"),
        "NoOfDigits": digits,
        "NoOfLetters": letters,
        "NoOfSpecialChars": special,
        "DigitRatio": digits / length,
        "LetterRatio": letters / length,
        "SpecialCharRatio": special / length,
        "PathLength": len(parsed.path),
        "QueryLength": len(parsed.query),
        "EncodedCharacters": len(
            re.findall(r"%[0-9a-fA-F]{2}", url)
        ),
        "SuspiciousKeywords": sum(
            word in url.lower()
            for word in [
                "login", "verify", "secure",
                "account", "update", "password"
            ]
        )
    }


if __name__ == "__main__":
    df = pd.read_csv("dataset/cleaned_dataset.csv")

    print("=" * 55)
    print("URL FEATURE EXTRACTION")
    print("=" * 55)

    records = []
    invalid = 0

    for url, label in zip(df["URL"], df["label"]):
        features = extract_features(url)

        if features is None:
            invalid += 1
            continue

        features["label"] = label
        records.append(features)

    result = pd.DataFrame(records)

    result.to_csv(
        "dataset/features_dataset.csv",
        index=False
    )

    print("Input records:", len(df))
    print("Invalid URLs skipped:", invalid)
    print("Processed records:", len(result))
    print("Extracted features:", result.shape[1] - 1)

    print("\nClass distribution:")
    print(result["label"].value_counts())

    print("\nFeature dataset saved successfully.")
    print("Feature extraction completed.")
