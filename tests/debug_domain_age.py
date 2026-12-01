"""Esempio eseguibile per ispezionare il calcolo dell'età dei domini."""

import json
from math import isclose, log1p

import pandas as pd

from astrodetection import compute_domain_age_metrics, extract_domain_observations


def main():
    posts = pd.DataFrame(
        [
            {
                "expanded_urls": [
                    "https://news.example.co.uk/article",
                    "https://www.example.co.uk/another",
                    "https://t.co/short",
                    "https://localhost/",
                ],
                "tweet_date": "2025-01-02T00:00:00Z",
            },
            {
                "expanded_urls": [
                    "https://news.example.co.uk/article",
                    "https://shop.bücher.de/",
                    "https://example.org/",
                ],
                "tweet_date": "2025-01-03T13:00:00+01:00",
            },
        ]
    )
    registration_dates = {
        "example.co.uk": "2025-01-01",
        "xn--bcher-kva.de": "2025-01-04",
    }

    print("1. Post in ingresso")
    for row in posts.itertuples(index=False):
        print(f"   {row.tweet_date}")
        for url in row.expanded_urls:
            print(f"     {url}")
    print("\n   Esclusione esplicita di t.co. localhost non ha un suffisso pubblico.")

    # Con pdb, usa step (s) su questa chiamata per seguire la normalizzazione.
    observations = extract_domain_observations(
        posts, url_col="expanded_urls", date_col="tweet_date", exclude_domains=("t.co",)
    )
    expected_observations = pd.DataFrame(
        [
            ("example.co.uk", posts.at[0, "tweet_date"]),
            ("example.co.uk", posts.at[1, "tweet_date"]),
            ("xn--bcher-kva.de", posts.at[1, "tweet_date"]),
            ("example.org", posts.at[1, "tweet_date"]),
        ],
        columns=["domain", "shared_at"],
        dtype=object,
    )
    pd.testing.assert_frame_equal(observations, expected_observations)

    print("\n2. Una riga per post e dominio registrabile")
    print(observations.to_string(index=False))
    print("\n   Date di registrazione di esempio (UTC)")
    print(json.dumps(registration_dates, indent=2))

    print("\n3. Contributo alla metrica di ogni osservazione")
    explanations = [
        "1 giorno tra registrazione e condivisione",
        "2,5 giorni dopo la conversione in UTC",
        "registrazione successiva alla condivisione",
        "data di registrazione assente",
    ]
    for index, row in enumerate(observations.itertuples(index=False)):
        single = compute_domain_age_metrics(observations.iloc[[index]], registration_dates)
        contribution = single["mean_log1p_domain_age_days"]
        result = "esclusa dalla media" if contribution is None else f"log1p = {contribution:.6f}"
        print(f"   {row.domain} | {explanations[index]} | {result}")

    # Usa step (s) anche qui per seguire il calcolo su tutte le osservazioni.
    metrics = compute_domain_age_metrics(observations, registration_dates)
    expected_mean = (log1p(1) + log1p(2.5)) / 2
    print("\n4. Risultato complessivo")
    print(json.dumps(metrics, indent=2, allow_nan=False))
    print(f"   Media attesa (log1p(1) + log1p(2.5)) / 2 = {expected_mean:.6f}")
    assert metrics["domain_age_candidate_pairs"] == 4
    assert metrics["domain_age_valid_pairs"] == 2
    assert isclose(metrics["mean_log1p_domain_age_days"], expected_mean)
    print("   Verifiche superate.")


if __name__ == "__main__":
    main()
